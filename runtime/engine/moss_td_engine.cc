// Copyright 2026. Apache-2.0.
// Thin C++ MOSS-TD engine on the LiteRT C API (CompiledModel + TensorBuffer).
//
// Origin: vieenrose/LiteRT@ac002ab litert/samples/asr/moss_td/engine_cpp/moss_td_engine.cc
// MOSS-TD Edge modifications: --threads (explicit XNNPACK CPU thread count via
// LrtCpuOptions; the runtime default picks too few threads); speculative decoding
// with the DFlash2 draft (--draft D.tflite --selector S.bin), lossless greedy.
// The spec path needs the graphs from conversion/spec/export_spec.py
// (decoder with `aux` output + verify_8, embedder with logits_8, dflash2 draft).
//
// The decoder KV cache lives in TensorBuffers that are passed as BOTH inputs
// and outputs of every prefill/decode invocation (buffer aliasing), so the
// cache never crosses the host boundary and exists exactly once.
//
// Front end (mel + tokenization) is precomputed host-side; this binary
// measures the engine: encoder -> fuse -> prefill -> greedy decode.
//
// Usage:
//   moss_td_engine --encoder E.tflite --embedder M.tflite --decoder D.tflite \
//     --mel mel.bin --toklens lens.bin --ids ids.bin --out tokens.bin \
//     [--max-new 5120]
//
// mel.bin: n_chunks * 80 * 3000 f32; lens.bin: n_chunks i32 (audio tokens per
// chunk); ids.bin: prompt token ids i32 (audio placeholders = 151671).

#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "litert/c/litert_common.h"
#include "litert/c/litert_environment.h"
#include "litert/c/litert_model.h"
#include "litert/c/litert_model_types.h"
#include "litert/c/litert_compiled_model.h"
#include "litert/c/litert_tensor_buffer.h"
#include "litert/c/litert_tensor_buffer_types.h"
#include "litert/c/litert_tensor_buffer_requirements.h"
#include "litert/c/litert_options.h"
#include "litert/c/litert_opaque_options.h"
#include "../frontend/frontend.h"

#define CHECK_OK(expr)                                                    \
  do {                                                                    \
    LiteRtStatus s_ = (expr);                                             \
    if (s_ != kLiteRtStatusOk) {                                          \
      fprintf(stderr, "FATAL %s:%d: %s -> %d\n", __FILE__, __LINE__, #expr, \
              (int)s_);                                                   \
      exit(1);                                                            \
    }                                                                     \
  } while (0)

static const int32_t kAudioTokenId = 151671;
static const int32_t kEosTokenId = 151645;
static const int kHidden = 1024;
static int g_num_threads = 0;  // 0 = runtime default
// XNNPACK weight cache: packed weights live in a file-backed mmap (<model>.xnncache)
// instead of anonymous memory, so Android can drop them under pressure rather than
// swapping, and the second (repacked) copy of the weights stops counting as dirty RSS.
static bool g_weight_cache = false;

static double now_s() {
  using namespace std::chrono;
  return duration_cast<duration<double>>(
             steady_clock::now().time_since_epoch())
      .count();
}

static long read_status_kb(const char* key) {
  FILE* f = fopen("/proc/self/status", "r");
  if (!f) return -1;
  char line[256];
  long val = -1;
  size_t klen = strlen(key);
  while (fgets(line, sizeof(line), f)) {
    if (!strncmp(line, key, klen)) {
      val = atol(line + klen + 1);
      break;
    }
  }
  fclose(f);
  return val;
}

static void stage(const char* name) {
  fprintf(stderr, "[mem] %-40s VmRSS=%6.0f MB  VmHWM=%6.0f MB\n", name,
          read_status_kb("VmRSS:") / 1024.0, read_status_kb("VmHWM:") / 1024.0);
}

static std::vector<uint8_t> read_file(const std::string& p) {
  FILE* f = fopen(p.c_str(), "rb");
  if (!f) {
    fprintf(stderr, "cannot open %s\n", p.c_str());
    exit(1);
  }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(n);
  if (fread(buf.data(), 1, n, f) != (size_t)n) exit(1);
  fclose(f);
  return buf;
}

struct SigIO {
  LiteRtParamIndex index = 0;
  std::vector<std::string> in_names, out_names;
  std::vector<LiteRtTensorBuffer> in, out;   // not owned if aliased
};

struct KvStore {
  std::map<std::string, LiteRtTensorBuffer> bufs;  // canonical KV buffers
  size_t elem_bytes = 4;
  size_t kv_bytes_total = 0;
};

static bool is_kv_name(const std::string& n, std::string* key) {
  // match ...kv_k_<i> / ...kv_v_<i> / ...kv_cache_k_<i> variants
  size_t p = n.rfind("kv_");
  if (p == std::string::npos) return false;
  *key = n.substr(p);
  return true;
}

class Component {
 public:
  Component(LiteRtEnvironment env, const std::string& path, KvStore* kv)
      : env_(env), kv_(kv) {
    CHECK_OK(LiteRtCreateModelFromFile(env, path.c_str(), &model_));
    LiteRtOptions opts;
    CHECK_OK(LiteRtCreateOptions(&opts));
    CHECK_OK(LiteRtSetOptionsHardwareAccelerators(
        opts, kLiteRtHwAcceleratorCpu));
    if (g_num_threads > 0 || g_weight_cache) {
      // The prebuilt libLiteRt.so does not export the Lrt*CpuOptions helpers
      // (they are compiled into clients). Reproduce their wire format: a TOML
      // C string under the "xnnpack" identifier (see litert_cpu_options.cc).
      std::string toml;
      if (g_num_threads > 0)
        toml += "num_threads = " + std::to_string(g_num_threads) + "\n";
      if (g_weight_cache)
        toml += "weight_cache_file_path = \"" + path + ".xnncache\"\n";
      char* payload = new char[toml.size() + 1];
      memcpy(payload, toml.c_str(), toml.size() + 1);
      LiteRtOpaqueOptions opaque;
      CHECK_OK(LiteRtCreateOpaqueOptions(
          "xnnpack", payload, [](void* p) { delete[] static_cast<char*>(p); },
          &opaque));
      CHECK_OK(LiteRtAddOpaqueOptions(opts, opaque));  // takes ownership
    }
    CHECK_OK(LiteRtCreateCompiledModel(env, model_, opts, &cm_));
    LiteRtParamIndex nsigs = 0;
    CHECK_OK(LiteRtGetNumModelSignatures(model_, &nsigs));
    for (LiteRtParamIndex si = 0; si < nsigs; ++si) {
      LiteRtSignature sig;
      CHECK_OK(LiteRtGetModelSignature(model_, si, &sig));
      const char* key_c = nullptr;
      CHECK_OK(LiteRtGetSignatureKey(sig, &key_c));
      SigIO io;
      io.index = si;
      LiteRtParamIndex nin = 0, nout = 0;
      CHECK_OK(LiteRtGetNumSignatureInputs(sig, &nin));
      CHECK_OK(LiteRtGetNumSignatureOutputs(sig, &nout));
      for (LiteRtParamIndex i = 0; i < nin; ++i) {
        const char* nm = nullptr;
        CHECK_OK(LiteRtGetSignatureInputName(sig, i, &nm));
        io.in_names.push_back(nm);
        io.in.push_back(make_buffer(sig, si, i, /*is_input=*/true, nm));
      }
      for (LiteRtParamIndex i = 0; i < nout; ++i) {
        const char* nm = nullptr;
        CHECK_OK(LiteRtGetSignatureOutputName(sig, i, &nm));
        io.out_names.push_back(nm);
        io.out.push_back(make_buffer(sig, si, i, /*is_input=*/false, nm));
      }
      sigs_[key_c] = io;
    }
  }

  ~Component() {
    // Destroy owned (non-aliased) buffers.
    for (auto b : owned_) LiteRtDestroyTensorBuffer(b);
    if (cm_) LiteRtDestroyCompiledModel(cm_);
    if (model_) LiteRtDestroyModel(model_);
  }

  SigIO& sig(const std::string& name) {
    auto it = sigs_.find(name);
    if (it == sigs_.end()) {
      fprintf(stderr, "signature %s not found\n", name.c_str());
      exit(1);
    }
    return it->second;
  }
  const std::map<std::string, SigIO>& sigs() const { return sigs_; }

  void run(SigIO& io) {
    CHECK_OK(LiteRtRunCompiledModel(cm_, io.index, io.in.size(),
                                    io.in.data(), io.out.size(),
                                    io.out.data()));
  }

  static void write_buf(LiteRtTensorBuffer b, const void* src, size_t bytes) {
    void* host = nullptr;
    CHECK_OK(LiteRtLockTensorBuffer(b, &host, kLiteRtTensorBufferLockModeWrite));
    memcpy(host, src, bytes);
    CHECK_OK(LiteRtUnlockTensorBuffer(b));
  }
  static void read_buf(LiteRtTensorBuffer b, void* dst, size_t bytes) {
    void* host = nullptr;
    CHECK_OK(LiteRtLockTensorBuffer(b, &host, kLiteRtTensorBufferLockModeRead));
    memcpy(dst, host, bytes);
    CHECK_OK(LiteRtUnlockTensorBuffer(b));
  }
  static void zero_buf(LiteRtTensorBuffer b, size_t bytes) {
    void* host = nullptr;
    CHECK_OK(LiteRtLockTensorBuffer(b, &host, kLiteRtTensorBufferLockModeWrite));
    memset(host, 0, bytes);
    CHECK_OK(LiteRtUnlockTensorBuffer(b));
  }

 private:
  LiteRtTensorBuffer make_buffer(LiteRtSignature sig, LiteRtParamIndex si,
                                 LiteRtParamIndex ti, bool is_input,
                                 const std::string& name) {
    std::string kvkey;
    const bool kv = kv_ && is_kv_name(name, &kvkey);
    if (kv) {
      auto it = kv_->bufs.find(kvkey);
      if (it != kv_->bufs.end()) return it->second;  // alias existing
    }
    LiteRtTensor tensor;
    if (is_input) {
      CHECK_OK(LiteRtGetSignatureInputTensorByIndex(sig, ti, &tensor));
    } else {
      CHECK_OK(LiteRtGetSignatureOutputTensorByIndex(sig, ti, &tensor));
    }
    LiteRtRankedTensorType tt;
    CHECK_OK(LiteRtGetRankedTensorType(tensor, &tt));
    LiteRtTensorBufferRequirements reqs;
    if (is_input) {
      CHECK_OK(LiteRtGetCompiledModelInputBufferRequirements(cm_, si, ti,
                                                             &reqs));
    } else {
      CHECK_OK(LiteRtGetCompiledModelOutputBufferRequirements(cm_, si, ti,
                                                              &reqs));
    }
    size_t bytes = 0;
    CHECK_OK(LiteRtGetTensorBufferRequirementsBufferSize(reqs, &bytes));
    LiteRtTensorBuffer buf;
    CHECK_OK(LiteRtCreateManagedTensorBuffer(
        env_, kLiteRtTensorBufferTypeHostMemory, &tt, bytes, &buf));
    owned_.push_back(buf);
    if (kv) {
      kv_->bufs[kvkey] = buf;
      kv_->kv_bytes_total += bytes;
      zero_buf(buf, bytes);
    }
    return buf;
  }

  LiteRtEnvironment env_;
  KvStore* kv_;
  LiteRtModel model_ = nullptr;
  LiteRtCompiledModel cm_ = nullptr;
  std::map<std::string, SigIO> sigs_;
  std::vector<LiteRtTensorBuffer> owned_;
};

static int find_name(const std::vector<std::string>& names,
                     const char* needle) {
  for (size_t i = 0; i < names.size(); ++i)
    if (names[i].find(needle) != std::string::npos) return (int)i;
  fprintf(stderr, "input %s not found\n", needle);
  exit(1);
}

static int find_name_opt(const std::vector<std::string>& names,
                         const char* needle) {
  for (size_t i = 0; i < names.size(); ++i)
    if (names[i] == needle) return (int)i;
  return -1;
}

// DFlash2 candidate selector: fp16 codebooks (predecessor, successor), each
// [vocab, 256], memory-mapped. Greedy walk over each slot's unary top-16.
struct Selector {
  static constexpr int kRank = 256, kTopK = 16;
  const __fp16* pred = nullptr;
  const __fp16* succ = nullptr;
  int vocab = 0;
  void open(const std::string& path, int v) {
    vocab = v;
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
    struct stat st;
    fstat(fd, &st);
    size_t want = (size_t)2 * vocab * kRank * 2;
    if ((size_t)st.st_size != want) {
      fprintf(stderr, "selector size %lld != %zu\n", (long long)st.st_size, want);
      exit(1);
    }
    void* m = mmap(nullptr, want, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    pred = (const __fp16*)m;
    succ = pred + (size_t)vocab * kRank;
  }
  // unary: [slots, vocab]; selh: [slots, 256]
  void walk(int anchor, const float* unary, const float* selh, int slots,
            int32_t* out) const {
    int prev = anchor;
    std::vector<int> top(kTopK);
    for (int s = 0; s < slots; ++s) {
      const float* u = unary + (size_t)s * vocab;
      // top-16 by unary score (small insertion-sorted buffer)
      int n = 0;
      for (int i = 0; i < vocab; ++i) {
        if (n < kTopK) {
          int j = n++;
          while (j > 0 && u[top[j - 1]] < u[i]) { top[j] = top[j - 1]; --j; }
          top[j] = i;
        } else if (u[i] > u[top[kTopK - 1]]) {
          int j = kTopK - 1;
          while (j > 0 && u[top[j - 1]] < u[i]) { top[j] = top[j - 1]; --j; }
          top[j] = i;
        }
      }
      float ctx[kRank];
      const __fp16* pr = pred + (size_t)prev * kRank;
      const float* h = selh + (size_t)s * kRank;
      for (int r = 0; r < kRank; ++r) ctx[r] = (float)pr[r] * h[r];
      int best = top[0];
      float best_score = -INFINITY;
      for (int k = 0; k < kTopK; ++k) {
        const __fp16* sc = succ + (size_t)top[k] * kRank;
        float dot = 0.f;
        for (int r = 0; r < kRank; ++r) dot += (float)sc[r] * ctx[r];
        float score = u[top[k]] + dot;
        if (score > best_score) { best_score = score; best = top[k]; }
      }
      out[s] = best;
      prev = best;
    }
  }
};

int main(int argc, char** argv) {
  std::string enc_p, emb_p, dec_p, mel_p, lens_p, ids_p, out_p, drf_p, sel_p;
  std::string wav_p, fe_dir, text_p;  // native front end: --wav x.wav --frontend assets/ [--text out.txt]
  int max_new = 5120;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    const bool has_val = i + 1 < argc;
    if (!has_val && a != "--weight-cache") { fprintf(stderr, "missing value for %s\n", a.c_str()); return 2; }
    if (a == "--encoder") enc_p = argv[++i];
    else if (a == "--embedder") emb_p = argv[++i];
    else if (a == "--decoder") dec_p = argv[++i];
    else if (a == "--mel") mel_p = argv[++i];
    else if (a == "--toklens") lens_p = argv[++i];
    else if (a == "--ids") ids_p = argv[++i];
    else if (a == "--out") out_p = argv[++i];
    else if (a == "--max-new") max_new = atoi(argv[++i]);
    else if (a == "--threads") g_num_threads = atoi(argv[++i]);
    else if (a == "--weight-cache") g_weight_cache = true;
    else if (a == "--wav") wav_p = argv[++i];
    else if (a == "--frontend") fe_dir = argv[++i];
    else if (a == "--text") text_p = argv[++i];
    else if (a == "--draft") drf_p = argv[++i];
    else if (a == "--selector") sel_p = argv[++i];
  }
  const bool spec = !drf_p.empty();
  if (spec && sel_p.empty()) { fprintf(stderr, "--draft needs --selector\n"); return 2; }
  stage("baseline");

  LiteRtEnvironment env;
  CHECK_OK(LiteRtCreateEnvironment(0, nullptr, &env));

  // ---- inputs: native front end (--wav) or host-prepared files (--mel/--toklens/--ids) ----
  std::vector<uint8_t> mel_raw, lens_raw, ids_raw;
  double fe_s = 0, audio_s = 0;
  if (!wav_p.empty()) {
    if (fe_dir.empty()) { fprintf(stderr, "--wav needs --frontend <assets dir>\n"); return 2; }
    double tf = now_s();
    auto pcm = mosstd::read_wav(wav_p);
    audio_s = pcm.size() / 16000.0;
    auto lens = mosstd::chunk_token_lengths(pcm.size());
    mosstd::LogMel mel(fe_dir + "/mel_filters_80x201.f32");
    mel_raw.resize(lens.size() * mosstd::kMels * mosstd::kFrames * 4);
    float* feats = (float*)mel_raw.data();
    for (size_t c = 0; c < lens.size(); ++c) {
      size_t s = c * mosstd::kChunkSamples;
      mel.chunk(pcm.data() + s, (int)std::min<size_t>(mosstd::kChunkSamples, pcm.size() - s),
                feats + c * mosstd::kMels * mosstd::kFrames);
    }
    int n_audio = 0;
    for (int l : lens) n_audio += l;
    auto ids = mosstd::Prompt(fe_dir + "/prompt.bin").build(n_audio);
    lens_raw.resize(lens.size() * 4);
    for (size_t c = 0; c < lens.size(); ++c) ((int32_t*)lens_raw.data())[c] = lens[c];
    ids_raw.resize(ids.size() * 4);
    memcpy(ids_raw.data(), ids.data(), ids_raw.size());
    fe_s = now_s() - tf;
    fprintf(stderr, "[frontend] %.2f s audio -> %zu chunks, %zu prompt ids in %.2f s\n", audio_s,
            lens.size(), ids.size(), fe_s);
  } else {
    mel_raw = read_file(mel_p);
    lens_raw = read_file(lens_p);
    ids_raw = read_file(ids_p);
  }
  const int n_chunks = lens_raw.size() / 4;
  const int32_t* tok_lens = (const int32_t*)lens_raw.data();
  const int S = ids_raw.size() / 4;
  const int32_t* ids = (const int32_t*)ids_raw.data();
  int n_audio = 0;
  for (int i = 0; i < n_chunks; ++i) n_audio += tok_lens[i];

  // ---- encoder (scoped: freed before decode) ----
  std::vector<float> audio_embeds((size_t)n_audio * kHidden);
  double t0 = now_s();
  {
    Component enc(env, enc_p, nullptr);
    auto& io = enc.sigs().begin()->first == "" ? enc.sig("")
               : const_cast<SigIO&>(enc.sigs().begin()->second);
    stage("encoder compiled");
    size_t mel_bytes = (size_t)80 * 3000 * 4;
    std::vector<float> chunk_out((size_t)375 * kHidden);
    int off = 0;
    for (int c = 0; c < n_chunks; ++c) {
      Component::write_buf(io.in[0], mel_raw.data() + (size_t)c * mel_bytes,
                           mel_bytes);
      enc.run(io);
      Component::read_buf(io.out[0], chunk_out.data(),
                          chunk_out.size() * 4);
      memcpy(audio_embeds.data() + (size_t)off * kHidden, chunk_out.data(),
             (size_t)tok_lens[c] * kHidden * 4);
      off += tok_lens[c];
    }
    stage("encoder done (pre-free)");
  }
  double enc_s = now_s() - t0;
  stage("encoder freed");

  // ---- embedder + decoder ----
  Component emb(env, emb_p, nullptr);
  KvStore kv;
  Component dec(env, dec_p, &kv);
  stage("embedder+decoder compiled (KV zeroed)");
  KvStore draft_kv;  // separate store: draft cache names collide with the decoder's
  Component* drf = spec ? new Component(env, drf_p, &draft_kv) : nullptr;
  if (spec) {
    stage("draft compiled (KV zeroed)");
    fprintf(stderr, "[draft] canonical KV bytes: %.0f MB (%zu tensors)\n",
            draft_kv.kv_bytes_total / 1e6, draft_kv.bufs.size());
  }
  fprintf(stderr, "[kv] canonical KV bytes: %.0f MB (%zu tensors)\n",
          kv.kv_bytes_total / 1e6, kv.bufs.size());

  // embed signatures inventory
  std::map<int, std::string> embed_sizes;  // n -> signature name
  for (auto& kvp : emb.sigs()) {
    if (kvp.first.rfind("embed_", 0) == 0)
      embed_sizes[atoi(kvp.first.c_str() + 6)] = kvp.first;
  }
  auto embed_tokens = [&](const int32_t* toks, int n, float* dst) {
    int i = 0;
    while (i < n) {
      int pick = -1;
      for (auto it = embed_sizes.rbegin(); it != embed_sizes.rend(); ++it)
        if (it->first <= n - i) { pick = it->first; break; }
      if (pick < 0) pick = embed_sizes.begin()->first;
      auto& sio = emb.sig(embed_sizes[pick]);
      std::vector<int32_t> padbuf(pick, 0);
      int real = n - i < pick ? n - i : pick;
      memcpy(padbuf.data(), toks + i, (size_t)real * 4);
      Component::write_buf(sio.in[0], padbuf.data(), (size_t)pick * 4);
      emb.run(sio);
      std::vector<float> outv((size_t)pick * kHidden);
      Component::read_buf(sio.out[0], outv.data(), outv.size() * 4);
      memcpy(dst + (size_t)i * kHidden, outv.data(),
             (size_t)real * kHidden * 4);
      i += real;
    }
  };

  // fused prompt embeddings
  std::vector<float> fused((size_t)S * kHidden);
  embed_tokens(ids, S, fused.data());
  {
    int k = 0;
    for (int p = 0; p < S; ++p)
      if (ids[p] == kAudioTokenId)
        memcpy(fused.data() + (size_t)p * kHidden,
               audio_embeds.data() + (size_t)k++ * kHidden, kHidden * 4);
    if (k != n_audio) { fprintf(stderr, "audio scatter mismatch\n"); exit(1); }
  }
  std::vector<float>().swap(audio_embeds);
  stage("fused embeds ready");

  // decoder signatures
  std::map<int, std::string> prefills;
  for (auto& kvp : dec.sigs())
    if (kvp.first.rfind("prefill_", 0) == 0)
      prefills[atoi(kvp.first.c_str() + 8)] = kvp.first;
  auto& dsig = dec.sig("decode");
  const int d_e = find_name(dsig.in_names, "input_embeds");
  const int d_p = find_name(dsig.in_names, "input_pos");
  const int d_m = find_name(dsig.in_names, "mask");
  const int d_h = find_name(dsig.out_names, "hidden");
  // kv_len from decode mask buffer size
  size_t mask_bytes1 = 0;
  {
    LiteRtRankedTensorType tt;
    CHECK_OK(LiteRtGetTensorBufferTensorType(dsig.in[d_m], &tt));
    mask_bytes1 = 4;
    int kvlen = tt.layout.dimensions[tt.layout.rank - 1];
    fprintf(stderr, "[dec] kv_len=%d prefill sizes:", kvlen);
    for (auto& p : prefills) fprintf(stderr, " %d", p.first);
    fprintf(stderr, "\n");
    mask_bytes1 = (size_t)kvlen * 4;
  }
  const int kv_len = mask_bytes1 / 4;

  // ---- prefill ----
  t0 = now_s();
  std::vector<float> last_hidden(kHidden);
  {
    int pos = 0;
    std::vector<float> mask;
    while (pos < S) {
      int pick = -1;
      for (auto it = prefills.rbegin(); it != prefills.rend(); ++it)
        if (it->first <= S - pos) { pick = it->first; break; }
      if (pick < 0) pick = prefills.begin()->first;
      auto& sio = dec.sig(prefills[pick]);
      const int e_i = find_name(sio.in_names, "input_embeds");
      const int p_i = find_name(sio.in_names, "input_pos");
      const int m_i = find_name(sio.in_names, "mask");
      const int h_o = find_name(sio.out_names, "hidden");
      int real = S - pos < pick ? S - pos : pick;
      std::vector<float> embn((size_t)pick * kHidden, 0.f);
      memcpy(embn.data(), fused.data() + (size_t)pos * kHidden,
             (size_t)real * kHidden * 4);
      Component::write_buf(sio.in[e_i], embn.data(), embn.size() * 4);
      std::vector<int32_t> ipos(pick);
      for (int r = 0; r < pick; ++r) ipos[r] = pos + r;
      Component::write_buf(sio.in[p_i], ipos.data(), ipos.size() * 4);
      mask.assign((size_t)pick * kv_len, -INFINITY);
      for (int r = 0; r < pick; ++r)
        for (int c2 = 0; c2 <= pos + r && c2 < kv_len; ++c2)
          mask[(size_t)r * kv_len + c2] = 0.f;
      Component::write_buf(sio.in[m_i], mask.data(), mask.size() * 4);
      dec.run(sio);
      std::vector<float> hid((size_t)pick * kHidden);
      Component::read_buf(sio.out[h_o], hid.data(), hid.size() * 4);
      if (spec) {  // feed this chunk's aux hidden states into the draft context cache
        const int a_o = find_name(sio.out_names, "aux");
        auto& cio = drf->sig("ctx_" + std::to_string(pick));
        std::vector<float> aux((size_t)pick * 3 * kHidden);
        Component::read_buf(sio.out[a_o], aux.data(), aux.size() * 4);
        Component::write_buf(cio.in[find_name(cio.in_names, "ctx_aux")], aux.data(), aux.size() * 4);
        Component::write_buf(cio.in[find_name(cio.in_names, "ctx_pos")], ipos.data(), ipos.size() * 4);
        drf->run(cio);
      }
      memcpy(last_hidden.data(), hid.data() + (size_t)(real - 1) * kHidden,
             kHidden * 4);
      pos += real;
    }
  }
  double prefill_s = now_s() - t0;
  stage("prefill done");

  // ---- greedy decode ----
  auto& lsig = emb.sig("logits");
  size_t vocab_bytes = 0;
  {
    LiteRtRankedTensorType tt;
    CHECK_OK(LiteRtGetTensorBufferTensorType(lsig.out[0], &tt));
    vocab_bytes = 4;
    for (unsigned r = 0; r < tt.layout.rank; ++r)
      vocab_bytes *= tt.layout.dimensions[r];
  }
  const int vocab = vocab_bytes / 4;
  std::vector<float> logits(vocab);
  Component::write_buf(lsig.in[0], last_hidden.data(), kHidden * 4);
  emb.run(lsig);
  Component::read_buf(lsig.out[0], logits.data(), vocab_bytes);

  std::vector<int32_t> new_ids;
  std::vector<float> mask1((size_t)kv_len, -INFINITY);
  std::vector<float> e1(kHidden), h1(kHidden);
  t0 = now_s();
  int p = S;
  // ---- speculative decode (DFlash2), lossless w.r.t. greedy ----
  int rounds = 0, accepted_total = 0;
  double t_draft = 0, t_unary = 0, t_select = 0, t_verify = 0, t_vlogits = 0;
  int hist[8] = {0};
  if (spec) {
    constexpr int B = 8;
    Selector sel;
    sel.open(sel_p, vocab);
    auto& pio = drf->sig("propose");
    auto& vio = dec.sig("verify_8");
    auto& l8 = emb.sig("logits_8");
    const int pa = find_name(pio.in_names, "ctx_aux"), pp = find_name(pio.in_names, "ctx_pos");
    const int pe = find_name(pio.in_names, "anchor_embed"), pb = find_name(pio.in_names, "blk_pos");
    const int pm = find_name(pio.in_names, "mask");
    const int ph = find_name(pio.out_names, "dhidden"), ps = find_name(pio.out_names, "selh");
    const int ve = find_name(vio.in_names, "input_embeds"), vp = find_name(vio.in_names, "input_pos");
    const int vm = find_name(vio.in_names, "mask");
    const int vh = find_name(vio.out_names, "hidden"), va = find_name(vio.out_names, "aux");
    const int dkv = kv_len + B;  // draft mask width: context cache + block
    std::vector<float> prev_aux((size_t)B * 3 * kHidden, 0.f), dh((size_t)B * kHidden, 0.f);
    std::vector<float> unary((size_t)B * vocab), selh((size_t)(B - 1) * 256);
    std::vector<float> pmask((size_t)B * dkv), vmask((size_t)B * kv_len), blk((size_t)B * kHidden);
    std::vector<float> vh8((size_t)B * kHidden), vl8((size_t)B * vocab);
    int prev_pos = S, anchor = 0;
    {
      int best = 0;
      for (int i = 1; i < vocab; ++i) if (logits[i] > logits[best]) best = i;
      anchor = best;
    }
    int L = S;
    while ((int)new_ids.size() < max_new) {
      new_ids.push_back(anchor);
      if (anchor == kEosTokenId) break;
      if (L + B > kv_len) { fprintf(stderr, "[spec] KV full at %d\n", L); break; }
      // -- draft: append last round's committed context rows, run the block
      double ts = now_s();
      int32_t cpos[B], bpos[B];
      for (int i = 0; i < B; ++i) { cpos[i] = prev_pos + i; bpos[i] = L + i; }
      Component::write_buf(pio.in[pa], prev_aux.data(), prev_aux.size() * 4);
      Component::write_buf(pio.in[pp], cpos, sizeof cpos);
      int32_t at = anchor;
      embed_tokens(&at, 1, e1.data());
      Component::write_buf(pio.in[pe], e1.data(), kHidden * 4);
      Component::write_buf(pio.in[pb], bpos, sizeof bpos);
      for (int r = 0; r < B; ++r)
        for (int c = 0; c < dkv; ++c)
          pmask[(size_t)r * dkv + c] =
              (c < L || (c >= kv_len && c - kv_len <= r)) ? 0.f : -INFINITY;
      Component::write_buf(pio.in[pm], pmask.data(), pmask.size() * 4);
      drf->run(pio);
      Component::read_buf(pio.out[ph], dh.data(), (size_t)(B - 1) * kHidden * 4);
      Component::read_buf(pio.out[ps], selh.data(), selh.size() * 4);
      double tu = now_s();
      t_draft += tu - ts;
      // -- full-vocab unary logits for the 7 slots (embedder logits_8; row 7 is padding)
      Component::write_buf(l8.in[0], dh.data(), dh.size() * 4);
      emb.run(l8);
      Component::read_buf(l8.out[0], unary.data(), unary.size() * 4);
      double tsel = now_s();
      t_unary += tsel - tu;
      int32_t props[B - 1];
      sel.walk(anchor, unary.data(), selh.data(), B - 1, props);
      double tv = now_s();
      t_select += tv - tsel;
      // -- verify [anchor, p1..p7] at positions L..L+7
      int32_t vt[B];
      vt[0] = anchor;
      for (int i = 0; i < B - 1; ++i) vt[i + 1] = props[i];
      embed_tokens(vt, B, blk.data());
      Component::write_buf(vio.in[ve], blk.data(), blk.size() * 4);
      Component::write_buf(vio.in[vp], bpos, sizeof bpos);
      for (int r = 0; r < B; ++r)
        for (int c = 0; c < kv_len; ++c)
          vmask[(size_t)r * kv_len + c] = c <= L + r ? 0.f : -INFINITY;
      Component::write_buf(vio.in[vm], vmask.data(), vmask.size() * 4);
      dec.run(vio);
      Component::read_buf(vio.out[vh], vh8.data(), vh8.size() * 4);
      Component::read_buf(vio.out[va], prev_aux.data(), prev_aux.size() * 4);
      double tvl = now_s();
      t_verify += tvl - tv;
      Component::write_buf(l8.in[0], vh8.data(), vh8.size() * 4);
      emb.run(l8);
      Component::read_buf(l8.out[0], vl8.data(), vl8.size() * 4);
      int g[B];
      for (int r = 0; r < B; ++r) {
        const float* row = vl8.data() + (size_t)r * vocab;
        int best = 0;
        for (int i = 1; i < vocab; ++i) if (row[i] > row[best]) best = i;
        g[r] = best;
      }
      t_vlogits += now_s() - tvl;
      int n = 0;
      while (n < B - 1 && props[n] == g[n]) ++n;
      ++rounds;
      accepted_total += n;
      ++hist[n];
      bool stop = false;
      for (int i = 0; i < n; ++i) {
        if (props[i] == kEosTokenId || (int)new_ids.size() >= max_new) {
          if (props[i] == kEosTokenId) new_ids.push_back(props[i]);
          stop = true;
          break;
        }
        new_ids.push_back(props[i]);
      }
      if (stop) break;
      prev_pos = L;
      L += n + 1;
      anchor = g[n];
    }
    p = L;
  }
  while (!spec && (int)new_ids.size() < max_new) {
    int best = 0;
    for (int i = 1; i < vocab; ++i)
      if (logits[i] > logits[best]) best = i;
    new_ids.push_back(best);
    if (best == kEosTokenId) break;
    if (p + 1 > kv_len) break;
    int32_t tk = best;
    embed_tokens(&tk, 1, e1.data());
    Component::write_buf(dsig.in[d_e], e1.data(), kHidden * 4);
    int32_t pp = p;
    Component::write_buf(dsig.in[d_p], &pp, 4);
    for (int c2 = 0; c2 < kv_len; ++c2)
      mask1[c2] = c2 <= p ? 0.f : -INFINITY;
    Component::write_buf(dsig.in[d_m], mask1.data(), mask1.size() * 4);
    dec.run(dsig);
    Component::read_buf(dsig.out[d_h], h1.data(), kHidden * 4);
    Component::write_buf(lsig.in[0], h1.data(), kHidden * 4);
    emb.run(lsig);
    Component::read_buf(lsig.out[0], logits.data(), vocab_bytes);
    ++p;
  }
  double dec_s = now_s() - t0;
  stage("decode done");

  if (!out_p.empty()) {
    FILE* f = fopen(out_p.c_str(), "wb");
    fwrite(new_ids.data(), 4, new_ids.size(), f);
    fclose(f);
  }
  if (!fe_dir.empty()) {  // native detokenizer + transcript parser
    std::string text = mosstd::Detokenizer(fe_dir + "/vocab.bin").decode(new_ids.data(), new_ids.size());
    auto segs = mosstd::parse_transcript(text);
    FILE* tf = text_p.empty() ? stdout : fopen(text_p.c_str(), "w");
    fprintf(tf, "%s\n", text.c_str());
    for (auto& s : segs)
      fprintf(tf, "[%7.2f - %7.2f] %-4s %s\n", s.start, s.end, s.speaker.c_str(), s.text.c_str());
    if (tf != stdout) fclose(tf);
    fprintf(stderr, "[frontend] %zu segments, %zu speakers\n", segs.size(),
            [&] { std::vector<std::string> u; for (auto& s : segs) if (std::find(u.begin(), u.end(), s.speaker) == u.end()) u.push_back(s.speaker); return u.size(); }());
  }
  if (audio_s > 0) {
    double total = fe_s + enc_s + prefill_s + dec_s;
    fprintf(stderr, "E2E frontend_s=%.2f total_s=%.2f audio_s=%.2f rtf=%.3f\n", fe_s, total, audio_s, total / audio_s);
  }
  fprintf(stderr,
          "STATS encoder_s=%.2f prefill_s=%.2f prompt_tokens=%d "
          "decode_s=%.2f new_tokens=%zu tok_per_s=%.2f peak_rss_mb=%.0f\n",
          enc_s, prefill_s, S, dec_s, new_ids.size(),
          new_ids.size() / dec_s, read_status_kb("VmHWM:") / 1024.0);
  if (spec) {
    fprintf(stderr,
            "SPEC rounds=%d tokens_per_round=%.2f mean_accepted=%.2f "
            "draft_s=%.2f unary_s=%.2f select_s=%.2f verify_s=%.2f verify_logits_s=%.2f "
            "hist=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
            rounds, rounds ? (double)new_ids.size() / rounds : 0.0,
            rounds ? (double)accepted_total / rounds : 0.0, t_draft, t_unary,
            t_select, t_verify, t_vlogits, hist[0], hist[1], hist[2], hist[3],
            hist[4], hist[5], hist[6], hist[7]);
    delete drf;
  }
  return 0;
}
