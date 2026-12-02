// MOSS-TD Edge native front end (header-only, no dependencies beyond the C++17 standard library).
//
//   WAV (16 kHz PCM16/float32, mono or stereo)  ->  Whisper log-mel [chunks][80][3000]
//   audio token counts per 30 s chunk           ->  prompt token ids (fixed prompt + time-marker audio span)
//   generated token ids                         ->  UTF-8 text (byte-level table, specials skipped)
//   "[t][Sxx]text[t]..."                         ->  segments {start, end, speaker, text}
//
// Assets (conversion/frontend/export_frontend_assets.py): mel_filters_80x201.f32, prompt.bin, vocab.bin.
// Semantics follow transformers' WhisperFeatureExtractor (numpy path) and the moss_td port's
// common.build_input_ids / chunk_token_lengths / audio_span_ids, which the exporter self-checks.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace mosstd {

constexpr int kSampleRate = 16000;
constexpr int kChunkSamples = 480000;  // 30 s
constexpr int kNfft = 400, kHop = 160, kBins = 201, kMels = 80, kFrames = 3000;

inline std::vector<uint8_t> read_all(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + p);
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> b(n);
  if (n && fread(b.data(), 1, n, f) != (size_t)n) { fclose(f); throw std::runtime_error("short read " + p); }
  fclose(f);
  return b;
}

// ---------------------------------------------------------------- WAV
// Mono float32 in [-1, 1]. Accepts PCM16 or IEEE float32, any channel count (averaged), 16 kHz only.
inline std::vector<float> read_wav(const std::string& path) {
  auto b = read_all(path);
  auto u16 = [&](size_t o) { return (uint32_t)b[o] | (uint32_t)b[o + 1] << 8; };
  auto u32 = [&](size_t o) { return u16(o) | u16(o + 2) << 16; };
  if (b.size() < 12 || memcmp(b.data(), "RIFF", 4) || memcmp(b.data() + 8, "WAVE", 4))
    throw std::runtime_error("not a RIFF/WAVE file: " + path);
  int fmt = 0, ch = 0, rate = 0, bits = 0;
  size_t pos = 12, data_off = 0, data_len = 0;
  while (pos + 8 <= b.size()) {
    uint32_t len = u32(pos + 4);
    if (!memcmp(b.data() + pos, "fmt ", 4)) {
      fmt = u16(pos + 8); ch = u16(pos + 10); rate = u32(pos + 12); bits = u16(pos + 22);
      if (fmt == 0xFFFE && len >= 26) fmt = u16(pos + 32);  // WAVE_FORMAT_EXTENSIBLE subformat
    } else if (!memcmp(b.data() + pos, "data", 4)) {
      data_off = pos + 8;
      data_len = std::min<size_t>(len, b.size() - data_off);
      break;
    }
    pos += 8 + len + (len & 1);
  }
  if (!data_off || ch <= 0) throw std::runtime_error("no fmt/data chunk: " + path);
  if (rate != kSampleRate) throw std::runtime_error("expected 16 kHz, got " + std::to_string(rate));
  const bool pcm16 = fmt == 1 && bits == 16, f32 = fmt == 3 && bits == 32;
  if (!pcm16 && !f32) throw std::runtime_error("unsupported WAV format (need PCM16 or float32)");
  const size_t frame = (size_t)ch * (bits / 8), n = data_len / frame;
  std::vector<float> out(n);
  const uint8_t* d = b.data() + data_off;
  for (size_t i = 0; i < n; ++i) {
    float acc = 0.f;
    for (int c = 0; c < ch; ++c) {
      const uint8_t* s = d + i * frame + (size_t)c * (bits / 8);
      if (pcm16) { int16_t v; memcpy(&v, s, 2); acc += v / 32768.f; }
      else { float v; memcpy(&v, s, 4); acc += v; }
    }
    out[i] = acc / ch;
  }
  return out;
}

// ---------------------------------------------------------------- log-mel
class LogMel {
 public:
  explicit LogMel(const std::string& filters_path) {
    auto raw = read_all(filters_path);
    if (raw.size() != (size_t)kMels * kBins * 4) throw std::runtime_error("bad mel filter file");
    filt_.resize((size_t)kMels * kBins);
    memcpy(filt_.data(), raw.data(), raw.size());
    // periodic Hann (window_function(400, "hann")) and real-DFT twiddles
    win_.resize(kNfft);
    for (int i = 0; i < kNfft; ++i) win_[i] = 0.5 - 0.5 * std::cos(2.0 * M_PI * i / kNfft);
    cos_.resize((size_t)kBins * kNfft);
    sin_.resize((size_t)kBins * kNfft);
    for (int k = 0; k < kBins; ++k)
      for (int n = 0; n < kNfft; ++n) {
        double a = 2.0 * M_PI * (double)((long)k * n % kNfft) / kNfft;
        cos_[(size_t)k * kNfft + n] = (float)std::cos(a);
        sin_[(size_t)k * kNfft + n] = (float)std::sin(a);
      }
  }

  // One 30 s chunk (<= 480000 samples, zero-padded) -> out[80*3000] row-major (mel, frame).
  void chunk(const float* x, int n, float* out) const {
    std::vector<float> sig((size_t)kChunkSamples + kNfft, 0.f);  // reflect-padded by n_fft/2 each side
    const int P = kNfft / 2;
    std::vector<float> padded(kChunkSamples, 0.f);
    memcpy(padded.data(), x, (size_t)std::min(n, kChunkSamples) * 4);
    for (int i = 0; i < kChunkSamples; ++i) sig[P + i] = padded[i];
    for (int i = 1; i <= P; ++i) {
      sig[P - i] = padded[i];                                  // reflect (no edge repeat)
      sig[P + kChunkSamples - 1 + i] = padded[kChunkSamples - 1 - i];
    }
    std::vector<float> frame(kNfft), power(kBins);
    float gmax = -INFINITY;
    for (int t = 0; t < kFrames; ++t) {  // frame 3000 (the 3001st) is dropped, as in the reference
      const float* s = sig.data() + (size_t)t * kHop;
      bool silent = true;
      for (int i = 0; i < kNfft; ++i) { frame[i] = (float)(s[i] * win_[i]); silent &= frame[i] == 0.f; }
      if (silent) {
        std::fill(power.begin(), power.end(), 0.f);
      } else {
        for (int k = 0; k < kBins; ++k) {
          const float* c = &cos_[(size_t)k * kNfft];
          const float* sn = &sin_[(size_t)k * kNfft];
          double re = 0, im = 0;
          for (int i = 0; i < kNfft; ++i) { re += frame[i] * c[i]; im += frame[i] * sn[i]; }
          power[k] = (float)(re * re + im * im);
        }
      }
      for (int m = 0; m < kMels; ++m) {
        const float* f = &filt_[(size_t)m * kBins];
        double acc = 0;
        for (int k = 0; k < kBins; ++k) acc += (double)f[k] * power[k];
        float v = (float)std::log10(std::max(acc, 1e-10));
        out[(size_t)m * kFrames + t] = v;
        gmax = std::max(gmax, v);
      }
    }
    const float floor_v = gmax - 8.f;
    for (size_t i = 0; i < (size_t)kMels * kFrames; ++i) out[i] = (std::max(out[i], floor_v) + 4.f) / 4.f;
  }

 private:
  std::vector<float> filt_, cos_, sin_;
  std::vector<double> win_;
};

// ---------------------------------------------------------------- Kaldi fbank (speaker embedding input)
// torchaudio.compliance.kaldi.fbank(x * 32768, num_mel_bins=80, frame_length=25, frame_shift=10, dither=0,
// window_type="hamming", 16 kHz) followed by per-utterance CMN, as the WeSpeaker LiteRT model card specifies.
// snip_edges, remove DC, preemphasis 0.97, 512-pt FFT, power spectrum, log(max(mel, FLT_EPSILON)).
class KaldiFbank {
 public:
  static constexpr int kWin = 400, kShift = 160, kFft = 512, kFBins = 257, kM = 80;
  explicit KaldiFbank(const std::string& banks_path) {
    auto raw = read_all(banks_path);
    if (raw.size() != (size_t)kM * kFBins * 4) throw std::runtime_error("bad kaldi mel bank file");
    banks_.resize((size_t)kM * kFBins);
    memcpy(banks_.data(), raw.data(), raw.size());
    win_.resize(kWin);
    for (int i = 0; i < kWin; ++i) win_[i] = 0.54 - 0.46 * std::cos(2.0 * M_PI * i / (kWin - 1));
    cos_.resize((size_t)kFBins * kWin);
    sin_.resize((size_t)kFBins * kWin);
    for (int k = 0; k < kFBins; ++k)
      for (int n = 0; n < kWin; ++n) {  // samples 400..511 are zero padding: skip them
        double a = 2.0 * M_PI * (double)((long)k * n % kFft) / kFft;
        cos_[(size_t)k * kWin + n] = (float)std::cos(a);
        sin_[(size_t)k * kWin + n] = (float)std::sin(a);
      }
  }
  static int num_frames(int n) { return n < kWin ? 0 : 1 + (n - kWin) / kShift; }

  // x: n samples in [-1,1]; out: [num_frames(n)][80], CMN applied.
  void compute(const float* x, int n, float* out) const {
    const int T = num_frames(n);
    std::vector<double> fr(kWin);
    std::vector<double> power(kFBins);
    const double eps = 1.1920928955078125e-07;  // torch.finfo(float32).eps
    for (int t = 0; t < T; ++t) {
      const float* s = x + (size_t)t * kShift;
      double mean = 0;
      for (int i = 0; i < kWin; ++i) { fr[i] = (double)s[i] * 32768.0; mean += fr[i]; }
      mean /= kWin;
      for (int i = 0; i < kWin; ++i) fr[i] -= mean;
      for (int i = kWin - 1; i > 0; --i) fr[i] -= 0.97 * fr[i - 1];
      fr[0] -= 0.97 * fr[0];
      for (int i = 0; i < kWin; ++i) fr[i] *= win_[i];
      for (int k = 0; k < kFBins; ++k) {
        const float* c = &cos_[(size_t)k * kWin];
        const float* sn = &sin_[(size_t)k * kWin];
        double re = 0, im = 0;
        for (int i = 0; i < kWin; ++i) { re += fr[i] * c[i]; im += fr[i] * sn[i]; }
        power[k] = re * re + im * im;
      }
      for (int m = 0; m < kM; ++m) {
        const float* b = &banks_[(size_t)m * kFBins];
        double acc = 0;
        for (int k = 0; k < kFBins; ++k) acc += b[k] * power[k];
        out[(size_t)t * kM + m] = (float)std::log(std::max(acc, eps));
      }
    }
    for (int m = 0; m < kM; ++m) {  // CMN over frames
      double mu = 0;
      for (int t = 0; t < T; ++t) mu += out[(size_t)t * kM + m];
      mu /= std::max(T, 1);
      for (int t = 0; t < T; ++t) out[(size_t)t * kM + m] -= (float)mu;
    }
  }

 private:
  std::vector<float> banks_, cos_, sin_;
  std::vector<double> win_;
};

// Audio tokens per 30 s chunk: (n-1)//(hop*2*merge)+1  (12.5 tokens/s).
inline std::vector<int> chunk_token_lengths(size_t n_samples) {
  std::vector<int> out;
  for (size_t s = 0; s < n_samples; s += kChunkSamples) {
    size_t n = std::min<size_t>(kChunkSamples, n_samples - s);
    out.push_back((int)((n - 1) / (kHop * 2 * 4)) + 1);
  }
  return out;
}

// ---------------------------------------------------------------- prompt
struct Prompt {
  std::vector<int32_t> before, after;
  int32_t digits[10] = {0}, audio_id = 0, eos_id = 0, every_s = 5, tokens_per_marker = 62;

  explicit Prompt(const std::string& path) {
    auto raw = read_all(path);
    const int32_t* v = (const int32_t*)raw.data();
    size_t n = raw.size() / 4, i = 0;
    auto take = [&](std::vector<int32_t>& dst) {
      int32_t k = v[i++];
      dst.assign(v + i, v + i + k);
      i += k;
    };
    take(before);
    take(after);
    for (int d = 0; d < 10; ++d) digits[d] = v[i++];
    audio_id = v[i++]; eos_id = v[i++]; every_s = v[i++]; tokens_per_marker = v[i++];
    if (i != n) throw std::runtime_error("bad prompt.bin");
  }

  // Port of common.audio_span_ids + build_input_ids.
  std::vector<int32_t> build(int n_audio) const {
    std::vector<int32_t> ids(before);
    const double duration = n_audio / 12.5;
    int consumed = 0;
    for (int sec = every_s; sec <= (int)duration; sec += every_s) {
      int pos = (sec / every_s) * tokens_per_marker, seg = pos - consumed;
      if (seg > 0) { ids.insert(ids.end(), seg, audio_id); consumed += seg; }
      for (char ch : std::to_string(sec)) ids.push_back(digits[ch - '0']);
    }
    if (n_audio - consumed > 0) ids.insert(ids.end(), n_audio - consumed, audio_id);
    ids.insert(ids.end(), after.begin(), after.end());
    return ids;
  }
};

// ---------------------------------------------------------------- detokenizer
class Detokenizer {
 public:
  explicit Detokenizer(const std::string& path) : raw_(read_all(path)) {
    memcpy(&v_, raw_.data(), 4);
    off_ = (const uint32_t*)(raw_.data() + 4);
    bytes_ = (const char*)(raw_.data() + 4 + 4 * ((size_t)v_ + 1));
  }
  std::string decode(const int32_t* ids, size_t n) const {
    std::string s;
    for (size_t i = 0; i < n; ++i)
      if (ids[i] >= 0 && (uint32_t)ids[i] < v_) s.append(bytes_ + off_[ids[i]], off_[ids[i] + 1] - off_[ids[i]]);
    return s;
  }

 private:
  std::vector<uint8_t> raw_;
  uint32_t v_ = 0;
  const uint32_t* off_ = nullptr;
  const char* bytes_ = nullptr;
};

// ---------------------------------------------------------------- transcript parser
struct Segment {
  double start = -1, end = -1;
  std::string speaker, text;
};

// "[5.37][S01]text[9.61][10.24][S01]more[27.31]" -> segments. A bracket holding a number is a timestamp,
// "[Sxx]" a speaker tag; anything else (including unmatched brackets) stays in the text.
inline std::vector<Segment> parse_transcript(const std::string& s, double offset_s = 0.0) {
  std::vector<Segment> segs;
  Segment cur;
  bool open = false;
  size_t i = 0;
  auto flush = [&](double end) {
    cur.end = end;
    size_t a = cur.text.find_first_not_of(' '), b = cur.text.find_last_not_of(' ');
    cur.text = a == std::string::npos ? "" : cur.text.substr(a, b - a + 1);
    segs.push_back(cur);
    cur = Segment();
    open = false;
  };
  while (i < s.size()) {
    if (s[i] == '[') {
      size_t j = s.find(']', i);
      if (j != std::string::npos) {
        std::string tag = s.substr(i + 1, j - i - 1);
        char* e = nullptr;
        double t = strtod(tag.c_str(), &e);
        if (!tag.empty() && e && *e == '\0') {
          if (open && (!cur.text.empty() || !cur.speaker.empty())) flush(t + offset_s);
          else { cur.start = t + offset_s; open = true; }
          i = j + 1;
          continue;
        }
        if (tag.size() >= 2 && tag[0] == 'S' && isdigit((unsigned char)tag[1])) {
          cur.speaker = tag;
          if (!open) open = true;
          i = j + 1;
          continue;
        }
      }
    }
    cur.text.push_back(s[i++]);
  }
  if (open && (!cur.text.empty() || !cur.speaker.empty())) flush(-1);
  return segs;
}

}  // namespace mosstd
