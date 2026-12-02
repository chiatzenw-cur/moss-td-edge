// Front-end CLI for parity tests and debugging.
//   frontend_tool prep   <wav> <assets_dir> <out_prefix>   -> <prefix>_mel.bin, _lens.bin, _ids.bin
//   frontend_tool decode <tokens.bin> <assets_dir>         -> transcript + segments (JSON lines)
#include <chrono>

#include "frontend.h"

using namespace mosstd;

static void write_file(const std::string& p, const void* d, size_t n) {
  FILE* f = fopen(p.c_str(), "wb");
  if (!f || fwrite(d, 1, n, f) != n) { fprintf(stderr, "write failed %s\n", p.c_str()); exit(1); }
  fclose(f);
}

static std::string json_escape(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') o += "\\n";
    else o += c;
  }
  return o;
}

int main(int argc, char** argv) {
  if (argc < 4) { fprintf(stderr, "usage: see header\n"); return 2; }
  std::string mode = argv[1], dir = argv[3];
  if (mode == "prep" && argc >= 5) {
    auto t0 = std::chrono::steady_clock::now();
    auto pcm = read_wav(argv[2]);
    auto lens = chunk_token_lengths(pcm.size());
    LogMel mel(dir + "/mel_filters_80x201.f32");
    std::vector<float> feats((size_t)lens.size() * kMels * kFrames);
    for (size_t c = 0; c < lens.size(); ++c) {
      size_t s = c * kChunkSamples;
      mel.chunk(pcm.data() + s, (int)std::min<size_t>(kChunkSamples, pcm.size() - s),
                feats.data() + c * kMels * kFrames);
    }
    int n_audio = 0;
    for (int l : lens) n_audio += l;
    auto ids = Prompt(dir + "/prompt.bin").build(n_audio);
    std::string pre = argv[4];
    write_file(pre + "_mel.bin", feats.data(), feats.size() * 4);
    std::vector<int32_t> l32(lens.begin(), lens.end());
    write_file(pre + "_lens.bin", l32.data(), l32.size() * 4);
    write_file(pre + "_ids.bin", ids.data(), ids.size() * 4);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("prep: %.2f s audio, %zu chunks, %d audio tokens, %zu prompt ids, %.0f ms\n",
           pcm.size() / 16000.0, lens.size(), n_audio, ids.size(), ms);
  } else if (mode == "spkfb" && argc >= 5) {  // speaker fbank of the first 5.015 s (tile-padded), CMN'd
    auto pcm = read_wav(argv[2]);
    const int N = 80240;
    std::vector<float> snip(N);
    for (int i = 0; i < N; ++i) snip[i] = pcm[i % pcm.size()];
    KaldiFbank fb(dir + "/kaldi_mel_80x257.f32");
    std::vector<float> out((size_t)KaldiFbank::num_frames(N) * 80);
    fb.compute(snip.data(), N, out.data());
    write_file(argv[4], out.data(), out.size() * 4);
    printf("spkfb: %d frames\n", KaldiFbank::num_frames(N));
  } else if (mode == "decode") {
    auto raw = read_all(argv[2]);
    Detokenizer dt(dir + "/vocab.bin");
    std::string text = dt.decode((const int32_t*)raw.data(), raw.size() / 4);
    printf("TEXT %s\n", text.c_str());
    for (auto& s : parse_transcript(text))
      printf("{\"start\": %.2f, \"end\": %.2f, \"speaker\": \"%s\", \"text\": \"%s\"}\n", s.start, s.end,
             s.speaker.c_str(), json_escape(s.text).c_str());
  } else {
    fprintf(stderr, "unknown mode\n");
    return 2;
  }
  return 0;
}
