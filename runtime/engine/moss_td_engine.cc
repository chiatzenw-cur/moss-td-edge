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
#include <memory>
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

// ============================================================================
// MOSS-TD Edge: transcriber (one <=90 s window) + long-audio windowing with
// cross-window speaker linking. Spliced after the Component/Selector code.
// ============================================================================

struct WinStats {
  double enc_s = 0, prefill_s = 0, dec_s = 0;
  int prompt = 0, rounds = 0, accepted = 0, hist[8] = {0};
  size_t new_tokens = 0;
  double t_draft = 0, t_unary = 0, t_select = 0, t_verify = 0, t_vlogits = 0;
  void add(const WinStats& o) {
    enc_s += o.enc_s; prefill_s += o.prefill_s; dec_s += o.dec_s; prompt += o.prompt;
    rounds += o.rounds; accepted += o.accepted; new_tokens += o.new_tokens;
    for (int i = 0; i < 8; ++i) hist[i] += o.hist[i];
    t_draft += o.t_draft; t_unary += o.t_unary; t_select += o.t_select;
    t_verify += o.t_verify; t_vlogits += o.t_vlogits;
  }
};

class Transcriber {
 public:
  Transcriber(LiteRtEnvironment env, const std::string& enc_p, const std::string& emb_p,
              const std::string& dec_p, const std::string& drf_p, const std::string& sel_p)
      : env_(env), enc_p_(enc_p), emb_(env, emb_p, nullptr), dec_(env, dec_p, &kv_) {
    stage("embedder+decoder compiled (KV zeroed)");
    if (!drf_p.empty()) {
      drf_.reset(new Component(env, drf_p, &draft_kv_));
      stage("draft compiled (KV zeroed)");
      fprintf(stderr, "[draft] canonical KV bytes: %.0f MB\n", draft_kv_.kv_bytes_total / 1e6);
    }
    fprintf(stderr, "[kv] canonical KV bytes: %.0f MB (%zu tensors)\n", kv_.kv_bytes_total / 1e6, kv_.bufs.size());
    for (auto& kvp : emb_.sigs())
      if (kvp.first.rfind("embed_", 0) == 0) embed_sizes_[atoi(kvp.first.c_str() + 6)] = kvp.first;
    for (auto& kvp : dec_.sigs())
      if (kvp.first.rfind("prefill_", 0) == 0) prefills_[atoi(kvp.first.c_str() + 8)] = kvp.first;
    LiteRtRankedTensorType tt;
    CHECK_OK(LiteRtGetTensorBufferTensorType(dec_.sig("decode").in[find_name(dec_.sig("decode").in_names, "mask")], &tt));
    kv_len_ = tt.layout.dimensions[tt.layout.rank - 1];
    CHECK_OK(LiteRtGetTensorBufferTensorType(emb_.sig("logits").out[0], &tt));
    vocab_ = 1;
    for (unsigned r = 0; r < tt.layout.rank; ++r) vocab_ *= tt.layout.dimensions[r];
    if (drf_) sel_.open(sel_p, vocab_);
    fprintf(stderr, "[dec] kv_len=%d vocab=%d spec=%d\n", kv_len_, vocab_, drf_ ? 1 : 0);
  }
  int kv_len() const { return kv_len_; }

  void embed_tokens(const int32_t* toks, int n, float* dst) {
    int i = 0;
    while (i < n) {
      int pick = -1;
      for (auto it = embed_sizes_.rbegin(); it != embed_sizes_.rend(); ++it)
        if (it->first <= n - i) { pick = it->first; break; }
      if (pick < 0) pick = embed_sizes_.begin()->first;
      auto& sio = emb_.sig(embed_sizes_[pick]);
      std::vector<int32_t> padbuf(pick, 0);
      int real = n - i < pick ? n - i : pick;
      memcpy(padbuf.data(), toks + i, (size_t)real * 4);
      Component::write_buf(sio.in[0], padbuf.data(), (size_t)pick * 4);
      emb_.run(sio);
      std::vector<float> outv((size_t)pick * kHidden);
      Component::read_buf(sio.out[0], outv.data(), outv.size() * 4);
      memcpy(dst + (size_t)i * kHidden, outv.data(), (size_t)real * kHidden * 4);
      i += real;
    }
  }

  // mel: n_chunks x 80 x 3000; lens: audio tokens per chunk; ids: prompt (audio placeholders inside).
  std::vector<int32_t> run(const float* mel, const int32_t* tok_lens, int n_chunks, const int32_t* ids,
                           int S, int max_new, WinStats& st) {
    st.prompt = S;
    int n_audio = 0;
    for (int i = 0; i < n_chunks; ++i) n_audio += tok_lens[i];
    // ---- encoder (scoped per window: freed before decode)
    std::vector<float> audio_embeds((size_t)n_audio * kHidden);
    double t0 = now_s();
    {
      Component enc(env_, enc_p_, nullptr);
      auto& io = const_cast<SigIO&>(enc.sigs().begin()->second);
      const size_t mel_floats = (size_t)80 * 3000;
      std::vector<float> chunk_out((size_t)375 * kHidden);
      int off = 0;
      for (int c = 0; c < n_chunks; ++c) {
        Component::write_buf(io.in[0], mel + c * mel_floats, mel_floats * 4);
        enc.run(io);
        Component::read_buf(io.out[0], chunk_out.data(), chunk_out.size() * 4);
        memcpy(audio_embeds.data() + (size_t)off * kHidden, chunk_out.data(), (size_t)tok_lens[c] * kHidden * 4);
        off += tok_lens[c];
      }
    }
    st.enc_s = now_s() - t0;
    // ---- fused prompt embeddings
    std::vector<float> fused((size_t)S * kHidden);
    embed_tokens(ids, S, fused.data());
    {
      int k = 0;
      for (int p = 0; p < S; ++p)
        if (ids[p] == kAudioTokenId)
          memcpy(fused.data() + (size_t)p * kHidden, audio_embeds.data() + (size_t)k++ * kHidden, kHidden * 4);
      if (k != n_audio) { fprintf(stderr, "audio scatter mismatch\n"); exit(1); }
    }
    std::vector<float>().swap(audio_embeds);
    // ---- prefill (+ draft context)
    t0 = now_s();
    std::vector<float> last_hidden(kHidden), mask;
    for (int pos = 0; pos < S;) {
      int pick = -1;
      for (auto it = prefills_.rbegin(); it != prefills_.rend(); ++it)
        if (it->first <= S - pos) { pick = it->first; break; }
      if (pick < 0) pick = prefills_.begin()->first;
      auto& sio = dec_.sig(prefills_[pick]);
      const int e_i = find_name(sio.in_names, "input_embeds"), p_i = find_name(sio.in_names, "input_pos");
      const int m_i = find_name(sio.in_names, "mask"), h_o = find_name(sio.out_names, "hidden");
      const int real = S - pos < pick ? S - pos : pick;
      std::vector<float> embn((size_t)pick * kHidden, 0.f);
      memcpy(embn.data(), fused.data() + (size_t)pos * kHidden, (size_t)real * kHidden * 4);
      Component::write_buf(sio.in[e_i], embn.data(), embn.size() * 4);
      std::vector<int32_t> ipos(pick);
      for (int r = 0; r < pick; ++r) ipos[r] = pos + r;
      Component::write_buf(sio.in[p_i], ipos.data(), ipos.size() * 4);
      mask.assign((size_t)pick * kv_len_, -INFINITY);
      for (int r = 0; r < pick; ++r)
        for (int c2 = 0; c2 <= pos + r && c2 < kv_len_; ++c2) mask[(size_t)r * kv_len_ + c2] = 0.f;
      Component::write_buf(sio.in[m_i], mask.data(), mask.size() * 4);
      dec_.run(sio);
      std::vector<float> hid((size_t)pick * kHidden);
      Component::read_buf(sio.out[h_o], hid.data(), hid.size() * 4);
      if (drf_) {
        auto& cio = drf_->sig("ctx_" + std::to_string(pick));
        std::vector<float> aux((size_t)pick * 3 * kHidden);
        Component::read_buf(sio.out[find_name(sio.out_names, "aux")], aux.data(), aux.size() * 4);
        Component::write_buf(cio.in[find_name(cio.in_names, "ctx_aux")], aux.data(), aux.size() * 4);
        Component::write_buf(cio.in[find_name(cio.in_names, "ctx_pos")], ipos.data(), ipos.size() * 4);
        drf_->run(cio);
      }
      memcpy(last_hidden.data(), hid.data() + (size_t)(real - 1) * kHidden, kHidden * 4);
      pos += real;
    }
    st.prefill_s = now_s() - t0;
    // ---- first token
    auto& lsig = emb_.sig("logits");
    std::vector<float> logits(vocab_);
    Component::write_buf(lsig.in[0], last_hidden.data(), kHidden * 4);
    emb_.run(lsig);
    Component::read_buf(lsig.out[0], logits.data(), (size_t)vocab_ * 4);
    auto argmax = [&](const float* row) {
      int best = 0;
      for (int i = 1; i < vocab_; ++i) if (row[i] > row[best]) best = i;
      return best;
    };
    max_new = std::min(max_new, kv_len_ - S - 8);
    std::vector<int32_t> new_ids;
    std::vector<float> e1(kHidden), h1(kHidden);
    t0 = now_s();
    if (drf_) {
      constexpr int B = 8;
      auto& pio = drf_->sig("propose");
      auto& vio = dec_.sig("verify_8");
      auto& l8 = emb_.sig("logits_8");
      const int pa = find_name(pio.in_names, "ctx_aux"), pp = find_name(pio.in_names, "ctx_pos");
      const int pe = find_name(pio.in_names, "anchor_embed"), pb = find_name(pio.in_names, "blk_pos");
      const int pm = find_name(pio.in_names, "mask");
      const int ph = find_name(pio.out_names, "dhidden"), ps = find_name(pio.out_names, "selh");
      const int ve = find_name(vio.in_names, "input_embeds"), vp = find_name(vio.in_names, "input_pos");
      const int vm = find_name(vio.in_names, "mask");
      const int vh = find_name(vio.out_names, "hidden"), va = find_name(vio.out_names, "aux");
      const int dkv = kv_len_ + B;
      std::vector<float> prev_aux((size_t)B * 3 * kHidden, 0.f), dh((size_t)B * kHidden, 0.f);
      std::vector<float> unary((size_t)B * vocab_), selh((size_t)(B - 1) * 256);
      std::vector<float> pmask((size_t)B * dkv), vmask((size_t)B * kv_len_), blk((size_t)B * kHidden);
      std::vector<float> vh8((size_t)B * kHidden), vl8((size_t)B * vocab_);
      int prev_pos = S, L = S, anchor = argmax(logits.data());
      while ((int)new_ids.size() < max_new) {
        new_ids.push_back(anchor);
        if (anchor == kEosTokenId) break;
        if (L + B > kv_len_) { fprintf(stderr, "[spec] KV full at %d\n", L); break; }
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
            pmask[(size_t)r * dkv + c] = (c < L || (c >= kv_len_ && c - kv_len_ <= r)) ? 0.f : -INFINITY;
        Component::write_buf(pio.in[pm], pmask.data(), pmask.size() * 4);
        drf_->run(pio);
        Component::read_buf(pio.out[ph], dh.data(), (size_t)(B - 1) * kHidden * 4);
        Component::read_buf(pio.out[ps], selh.data(), selh.size() * 4);
        double tu = now_s();
        st.t_draft += tu - ts;
        Component::write_buf(l8.in[0], dh.data(), dh.size() * 4);
        emb_.run(l8);
        Component::read_buf(l8.out[0], unary.data(), unary.size() * 4);
        double tsel = now_s();
        st.t_unary += tsel - tu;
        int32_t props[B - 1];
        sel_.walk(anchor, unary.data(), selh.data(), B - 1, props);
        double tv = now_s();
        st.t_select += tv - tsel;
        int32_t vt[B];
        vt[0] = anchor;
        for (int i = 0; i < B - 1; ++i) vt[i + 1] = props[i];
        embed_tokens(vt, B, blk.data());
        Component::write_buf(vio.in[ve], blk.data(), blk.size() * 4);
        Component::write_buf(vio.in[vp], bpos, sizeof bpos);
        for (int r = 0; r < B; ++r)
          for (int c = 0; c < kv_len_; ++c) vmask[(size_t)r * kv_len_ + c] = c <= L + r ? 0.f : -INFINITY;
        Component::write_buf(vio.in[vm], vmask.data(), vmask.size() * 4);
        dec_.run(vio);
        Component::read_buf(vio.out[vh], vh8.data(), vh8.size() * 4);
        Component::read_buf(vio.out[va], prev_aux.data(), prev_aux.size() * 4);
        double tvl = now_s();
        st.t_verify += tvl - tv;
        Component::write_buf(l8.in[0], vh8.data(), vh8.size() * 4);
        emb_.run(l8);
        Component::read_buf(l8.out[0], vl8.data(), vl8.size() * 4);
        int g[B];
        for (int r = 0; r < B; ++r) g[r] = argmax(vl8.data() + (size_t)r * vocab_);
        st.t_vlogits += now_s() - tvl;
        int n = 0;
        while (n < B - 1 && props[n] == g[n]) ++n;
        ++st.rounds;
        st.accepted += n;
        ++st.hist[n];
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
    } else {
      auto& dsig = dec_.sig("decode");
      const int d_e = find_name(dsig.in_names, "input_embeds"), d_p = find_name(dsig.in_names, "input_pos");
      const int d_m = find_name(dsig.in_names, "mask"), d_h = find_name(dsig.out_names, "hidden");
      std::vector<float> mask1((size_t)kv_len_, -INFINITY);
      int p = S;
      while ((int)new_ids.size() < max_new) {
        int best = argmax(logits.data());
        new_ids.push_back(best);
        if (best == kEosTokenId || p + 1 > kv_len_) break;
        int32_t tk = best;
        embed_tokens(&tk, 1, e1.data());
        Component::write_buf(dsig.in[d_e], e1.data(), kHidden * 4);
        int32_t pp = p;
        Component::write_buf(dsig.in[d_p], &pp, 4);
        for (int c2 = 0; c2 < kv_len_; ++c2) mask1[c2] = c2 <= p ? 0.f : -INFINITY;
        Component::write_buf(dsig.in[d_m], mask1.data(), mask1.size() * 4);
        dec_.run(dsig);
        Component::read_buf(dsig.out[d_h], h1.data(), kHidden * 4);
        Component::write_buf(lsig.in[0], h1.data(), kHidden * 4);
        emb_.run(lsig);
        Component::read_buf(lsig.out[0], logits.data(), (size_t)vocab_ * 4);
        ++p;
      }
    }
    st.dec_s = now_s() - t0;
    st.new_tokens = new_ids.size();
    return new_ids;
  }

 private:
  LiteRtEnvironment env_;
  std::string enc_p_;
  KvStore kv_, draft_kv_;  // declared before the components that alias into them
  Component emb_, dec_;
  std::unique_ptr<Component> drf_;
  Selector sel_;
  std::map<int, std::string> embed_sizes_, prefills_;
  int kv_len_ = 0, vocab_ = 0;
};

// ---------------------------------------------------------------- speaker embedding (WeSpeaker, LiteRT)
class SpeakerEmbedder {
 public:
  static constexpr int kSnip = 80240;  // 5.015 s -> 500 frames
  SpeakerEmbedder(LiteRtEnvironment env, const std::string& model, const std::string& banks)
      : comp_(env, model, nullptr), fb_(banks) {}
  // L2-normalized mean of normalized 5.015 s piece embeddings; empty if < 0.1 s of audio.
  std::vector<float> embed(const std::vector<float>& pcm) {
    if (pcm.size() < 1600) return {};
    auto& io = const_cast<SigIO&>(comp_.sigs().begin()->second);
    std::vector<float> acc(256, 0.f), feat(500 * 80), e(256), snip(kSnip);
    int pieces = 0;
    for (size_t off = 0; off < pcm.size(); off += kSnip) {
      size_t n = std::min<size_t>(kSnip, pcm.size() - off);
      if (pieces > 0 && n < 2 * 16000) break;          // skip a short tail once we have a piece
      for (int i = 0; i < kSnip; ++i) snip[i] = pcm[off + i % n];  // tile-pad (np.resize)
      fb_.compute(snip.data(), kSnip, feat.data());
      Component::write_buf(io.in[0], feat.data(), feat.size() * 4);
      comp_.run(io);
      Component::read_buf(io.out[0], e.data(), 256 * 4);
      double nn = 0;
      for (float v : e) nn += (double)v * v;
      nn = std::sqrt(nn) + 1e-12;
      for (int i = 0; i < 256; ++i) acc[i] += (float)(e[i] / nn);
      ++pieces;
    }
    double nn = 0;
    for (float v : acc) nn += (double)v * v;
    nn = std::sqrt(nn) + 1e-12;
    for (float& v : acc) v = (float)(v / nn);
    return acc;
  }

 private:
  Component comp_;
  mosstd::KaldiFbank fb_;
};

// ---------------------------------------------------------------- windowing + linking
struct WSeg { int win; std::string local; double start, end; std::string text; int gid = -1; };
struct Unit { int win; std::string local; double dur = 0; std::vector<std::pair<double, double>> ranges;
              std::vector<float> emb; };

// Quietest 0.4 s frame in the last snap_s of the piece (port's pause_cut); returns seconds into the piece.
static double pause_cut(const float* x, size_t n, double window_s, double snap_s) {
  if (n < (size_t)(window_s * 16000)) return n / 16000.0;
  const size_t win = 6400, hop = 1600;
  size_t frm = n > (size_t)(snap_s * 16000) ? n - (size_t)(snap_s * 16000) : 0, best = n - win;
  double best_e = INFINITY;
  for (size_t o = frm; o + win <= n; o += hop) {
    double e = 0;
    for (size_t i = 0; i < win; ++i) e += (double)x[o + i] * x[o + i];
    if (e < best_e) { best_e = e; best = o; }
  }
  return (best + win / 2.0) / 16000.0;
}

static double dot(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += (double)a[i] * b[i];
  return s;
}

// Port of windowing.cluster_units: constrained agglomerative clustering of unit embeddings.
static std::vector<int> cluster_units(const std::vector<Unit>& units, double threshold) {
  const double kPenalty = 0.35, kMinUnitSeconds = 8.0;
  std::vector<int> keys;
  for (size_t i = 0; i < units.size(); ++i) if (!units[i].emb.empty()) keys.push_back((int)i);
  const int n = keys.size();
  std::vector<std::vector<int>> cl(n);
  std::vector<std::vector<float>> ce(n);
  std::vector<int> cn(n, 1);
  std::vector<bool> alive(n, true);
  for (int i = 0; i < n; ++i) { cl[i] = {keys[i]}; ce[i] = units[keys[i]].emb; }
  auto constrained = [&](int a, int b) {
    for (int u : cl[a]) for (int v : cl[b])
      if (units[u].win == units[v].win && units[u].local != units[v].local) return true;
    return false;
  };
  for (;;) {
    int bi = -1, bj = -1;
    double best = threshold;
    for (int i = 0; i < n; ++i) if (alive[i])
      for (int j = i + 1; j < n; ++j) if (alive[j]) {
        double eff = dot(ce[i], ce[j]) - (constrained(i, j) ? kPenalty : 0.0);
        if (eff > best) { best = eff; bi = i; bj = j; }
      }
    if (bi < 0) break;
    cl[bi].insert(cl[bi].end(), cl[bj].begin(), cl[bj].end());
    double nn = 0;
    for (size_t d = 0; d < ce[bi].size(); ++d) {
      ce[bi][d] = ce[bi][d] * cn[bi] + ce[bj][d] * cn[bj];
      nn += (double)ce[bi][d] * ce[bi][d];
    }
    nn = std::sqrt(nn) + 1e-12;
    for (float& v : ce[bi]) v = (float)(v / nn);
    cn[bi] += cn[bj];
    alive[bj] = false;
  }
  // fold tiny clusters (< 8 s of speech) into the most similar big one they may join
  std::vector<double> dur(n, 0);
  for (int i = 0; i < n; ++i) for (int u : cl[i]) dur[i] += units[u].dur;
  std::vector<int> tiny;
  bool any_big = false;
  for (int i = 0; i < n; ++i) if (alive[i]) { if (dur[i] >= kMinUnitSeconds) any_big = true; else tiny.push_back(i); }
  std::sort(tiny.begin(), tiny.end(), [&](int a, int b) { return dur[a] < dur[b]; });
  for (int i : tiny) {
    if (!any_big) break;
    int bj = -1;
    double best = -INFINITY;
    for (int j = 0; j < n; ++j)
      if (alive[j] && j != i && dur[j] >= kMinUnitSeconds && !constrained(i, j)) {
        double s = dot(ce[i], ce[j]);
        if (s > best) { best = s; bj = j; }
      }
    if (bj < 0) continue;
    cl[bj].insert(cl[bj].end(), cl[i].begin(), cl[i].end());
    alive[i] = false;
  }
  std::vector<int> gid(units.size(), -1);
  int g = 0;
  for (int i = 0; i < n; ++i) if (alive[i]) { for (int u : cl[i]) gid[u] = g; ++g; }
  return gid;
}

static std::string jesc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (c == '\n') o += "\\n";
    else if ((unsigned char)c < 0x20) o += ' ';
    else o += c;
  }
  return o;
}

int main(int argc, char** argv) {
  std::string enc_p, emb_p, dec_p, mel_p, lens_p, ids_p, out_p, drf_p, sel_p;
  std::string wav_p, fe_dir, text_p, spk_p, dump_p;
  int max_new = 5120;
  double window_s = 90.0, link_thr = 0.5;
  bool no_resume = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--weight-cache") { g_weight_cache = true; continue; }
    if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", a.c_str()); return 2; }
    std::string v = argv[++i];
    if (a == "--encoder") enc_p = v; else if (a == "--embedder") emb_p = v;
    else if (a == "--decoder") dec_p = v; else if (a == "--mel") mel_p = v;
    else if (a == "--toklens") lens_p = v; else if (a == "--ids") ids_p = v;
    else if (a == "--out") out_p = v; else if (a == "--max-new") max_new = atoi(v.c_str());
    else if (a == "--threads") g_num_threads = atoi(v.c_str());
    else if (a == "--wav") wav_p = v; else if (a == "--frontend") fe_dir = v;
    else if (a == "--text") text_p = v; else if (a == "--draft") drf_p = v;
    else if (a == "--selector") sel_p = v; else if (a == "--speaker") spk_p = v;
    else if (a == "--window") window_s = atof(v.c_str());
    else if (a == "--link-threshold") link_thr = atof(v.c_str());
    else if (a == "--dump-units") dump_p = v;
    else if (a == "--no-resume") no_resume = atoi(v.c_str()) != 0;
    else { fprintf(stderr, "unknown flag %s\n", a.c_str()); return 2; }
  }
  if (!drf_p.empty() && sel_p.empty()) { fprintf(stderr, "--draft needs --selector\n"); return 2; }
  stage("baseline");
  LiteRtEnvironment env;
  CHECK_OK(LiteRtCreateEnvironment(0, nullptr, &env));
  Transcriber tr(env, enc_p, emb_p, dec_p, drf_p, sel_p);
  WinStats total;

  // ---- legacy single-shot path: host-prepared mel/lens/ids
  if (wav_p.empty()) {
    auto mel_raw = read_file(mel_p), lens_raw = read_file(lens_p), ids_raw = read_file(ids_p);
    auto ids = tr.run((const float*)mel_raw.data(), (const int32_t*)lens_raw.data(), lens_raw.size() / 4,
                      (const int32_t*)ids_raw.data(), ids_raw.size() / 4, max_new, total);
    if (!out_p.empty()) { FILE* f = fopen(out_p.c_str(), "wb"); fwrite(ids.data(), 4, ids.size(), f); fclose(f); }
  } else {
    // ---- native front end + windowing + speaker linking
    if (fe_dir.empty()) { fprintf(stderr, "--wav needs --frontend <assets dir>\n"); return 2; }
    double tfe = now_s();
    auto pcm = mosstd::read_wav(wav_p);
    const double audio_s = pcm.size() / 16000.0;
    mosstd::LogMel melx(fe_dir + "/mel_filters_80x201.f32");
    mosstd::Prompt prompt(fe_dir + "/prompt.bin");
    mosstd::Detokenizer detok(fe_dir + "/vocab.bin");
    double fe_s = now_s() - tfe, spk_s = 0;
    std::vector<WSeg> segs;
    std::vector<int32_t> all_ids;
    std::vector<std::string> win_text;
    std::vector<std::pair<double, double>> win_span;
    const double snap = window_s >= 90 ? 12 : 5;
    const double kMinResumeAdvance = 10.0;  // never resume a window that advanced less than this (no loops)
    int n_resumed = 0;
    double cursor = 0;
    for (int w = 0; cursor < audio_s - 0.5; ++w) {
      size_t frm = (size_t)(cursor * 16000);
      size_t len = std::min(pcm.size() - frm, (size_t)(window_s * 16000));
      if (len < 16000) break;
      const bool last = frm + len >= pcm.size();
      double cut = last ? len / 16000.0 : pause_cut(pcm.data() + frm, len, window_s, snap);
      size_t n = (size_t)(cut * 16000);
      // front end for this window
      double t1 = now_s();
      auto lens = mosstd::chunk_token_lengths(n);
      std::vector<float> feats(lens.size() * mosstd::kMels * mosstd::kFrames);
      for (size_t c = 0; c < lens.size(); ++c) {
        size_t s = c * mosstd::kChunkSamples;
        melx.chunk(pcm.data() + frm + s, (int)std::min<size_t>(mosstd::kChunkSamples, n - s),
                   feats.data() + c * mosstd::kMels * mosstd::kFrames);
      }
      int n_audio = 0;
      for (int l : lens) n_audio += l;
      auto ids = prompt.build(n_audio);
      std::vector<int32_t> l32(lens.begin(), lens.end());
      fe_s += now_s() - t1;
      WinStats st;
      auto out = tr.run(feats.data(), l32.data(), l32.size(), ids.data(), ids.size(), max_new, st);
      total.add(st);
      all_ids.insert(all_ids.end(), out.begin(), out.end());
      std::string text = detok.decode(out.data(), out.size());
      auto parsed = mosstd::parse_transcript(text, cursor);
      // Output that ends without EOS ran out of decoder context (dense talk = many timestamp/speaker tokens):
      // keep only closed segments and end the window at the last closed timestamp, so the next window
      // re-decodes the rest with a fresh context instead of dropping it.
      const bool truncated = !no_resume && (out.empty() || out.back() != kEosTokenId);
      bool resumed = false;
      if (truncated) {
        double end_abs = -1;
        for (auto& s : parsed) if (s.end > 0) end_abs = std::max(end_abs, s.end);
        if (end_abs - cursor >= kMinResumeAdvance && end_abs < cursor + cut - 0.5) {
          fprintf(stderr, "[win %d] output hit the decoder context at %.1f s; resuming from there (window was %.1f-%.1f)\n",
                  w, end_abs, cursor, cursor + cut);
          cut = end_abs - cursor;
          resumed = true;
          ++n_resumed;
        }
      }
      win_text.push_back(text);
      win_span.push_back({cursor, cursor + cut});
      int kept = 0;
      for (auto& s : parsed) {
        if (s.start >= cursor + cut - 0.01 || s.text.empty()) continue;
        if (resumed && s.end <= 0) continue;  // the unclosed tail is re-decoded by the next window
        segs.push_back({w, s.speaker.empty() ? "S01" : s.speaker, s.start, s.end, s.text});
        ++kept;
      }
      fprintf(stderr, "[win %d] %.1f-%.1f s  prompt=%d tokens=%zu  enc=%.1f prefill=%.1f dec=%.1f  segs=%d  rss=%.0f MB\n",
              w, cursor, cursor + cut, st.prompt, st.new_tokens, st.enc_s, st.prefill_s, st.dec_s, kept,
              read_status_kb("VmRSS:") / 1024.0);
      cursor += cut;
      if (last && !resumed) break;
    }
    // ---- units: (window, local speaker) -> pooled audio (<= 30 s, segments capped at 12 s / next start)
    std::vector<Unit> units;
    auto unit_of = [&](int w, const std::string& l) {
      for (size_t i = 0; i < units.size(); ++i) if (units[i].win == w && units[i].local == l) return (int)i;
      units.push_back({w, l});
      return (int)units.size() - 1;
    };
    for (size_t i = 0; i < segs.size(); ++i) {
      const double win_end = win_span[segs[i].win].second;
      double nxt = (i + 1 < segs.size() && segs[i + 1].win == segs[i].win) ? segs[i + 1].start : win_end;
      double end = std::min({nxt, segs[i].start + 12.0, win_end});
      if (end <= segs[i].start) continue;
      Unit& u = units[unit_of(segs[i].win, segs[i].local)];
      u.ranges.push_back({segs[i].start, end});
      u.dur += end - segs[i].start;
    }
    if (!spk_p.empty()) {
      double t2 = now_s();
      SpeakerEmbedder se(env, spk_p, fe_dir + "/kaldi_mel_80x257.f32");
      for (auto& u : units) {
        std::vector<float> pooled;
        double budget = 30.0;
        for (auto& r : u.ranges) {
          double take = std::min(r.second - r.first, budget);
          if (take <= 0) break;
          size_t a = (size_t)(r.first * 16000), b = std::min(pcm.size(), (size_t)((r.first + take) * 16000));
          pooled.insert(pooled.end(), pcm.begin() + a, pcm.begin() + b);
          budget -= take;
        }
        u.emb = se.embed(pooled);
      }
      auto gid = cluster_units(units, link_thr);
      // renumber global speakers by first appearance
      std::map<int, int> order;
      for (auto& s : segs) {
        int g = gid[unit_of(s.win, s.local)];
        if (g >= 0 && !order.count(g)) { int k = order.size(); order[g] = k; }
      }
      for (auto& s : segs) {
        int g = gid[unit_of(s.win, s.local)];
        s.gid = g >= 0 ? order[g] : -1;
      }
      spk_s = now_s() - t2;
      fprintf(stderr, "[speakers] %zu units -> %zu global speakers (threshold %.2f) in %.2f s\n",
              units.size(), order.size(), link_thr, spk_s);
    }
    // ---- outputs
    if (!out_p.empty()) { FILE* f = fopen(out_p.c_str(), "wb"); fwrite(all_ids.data(), 4, all_ids.size(), f); fclose(f); }
    FILE* tf = text_p.empty() ? stdout : fopen(text_p.c_str(), "w");
    for (auto& s : segs) {
      char spk[16];
      if (s.gid >= 0) snprintf(spk, sizeof spk, "S%02d", s.gid + 1); else snprintf(spk, sizeof spk, "w%d%s", s.win, s.local.c_str());
      fprintf(tf, "[%7.2f - %7.2f] %-5s %s\n", s.start, s.end, spk, s.text.c_str());
    }
    if (tf != stdout) fclose(tf);
    if (!dump_p.empty()) {
      FILE* f = fopen(dump_p.c_str(), "w");
      fprintf(f, "{\"audio_s\": %.3f, \"windows\": [", audio_s);
      for (size_t w = 0; w < win_text.size(); ++w)
        fprintf(f, "%s{\"start\": %.3f, \"end\": %.3f, \"text\": \"%s\"}", w ? ", " : "", win_span[w].first,
                win_span[w].second, jesc(win_text[w]).c_str());
      fprintf(f, "], \"segments\": [");
      for (size_t i = 0; i < segs.size(); ++i)
        fprintf(f, "%s{\"win\": %d, \"local\": \"%s\", \"start\": %.3f, \"end\": %.3f, \"global\": %d, \"text\": \"%s\"}",
                i ? ", " : "", segs[i].win, segs[i].local.c_str(), segs[i].start, segs[i].end, segs[i].gid,
                jesc(segs[i].text).c_str());
      fprintf(f, "], \"units\": [");
      for (size_t i = 0; i < units.size(); ++i) {
        fprintf(f, "%s{\"win\": %d, \"local\": \"%s\", \"dur\": %.3f, \"emb\": [", i ? ", " : "", units[i].win,
                units[i].local.c_str(), units[i].dur);
        for (size_t d = 0; d < units[i].emb.size(); ++d) fprintf(f, "%s%.6f", d ? "," : "", units[i].emb[d]);
        fprintf(f, "]}");
      }
      fprintf(f, "]}\n");
      fclose(f);
    }
    const double tot = fe_s + total.enc_s + total.prefill_s + total.dec_s + spk_s;
    fprintf(stderr, "E2E windows=%zu resumed=%d frontend_s=%.2f speaker_s=%.2f total_s=%.2f audio_s=%.2f rtf=%.3f\n",
            win_text.size(), n_resumed, fe_s, spk_s, tot, audio_s, tot / audio_s);
  }
  fprintf(stderr, "STATS encoder_s=%.2f prefill_s=%.2f prompt_tokens=%d decode_s=%.2f new_tokens=%zu "
                  "tok_per_s=%.2f peak_rss_mb=%.0f\n", total.enc_s, total.prefill_s, total.prompt, total.dec_s,
          total.new_tokens, total.new_tokens / std::max(total.dec_s, 1e-9), read_status_kb("VmHWM:") / 1024.0);
  if (total.rounds)
    fprintf(stderr, "SPEC rounds=%d tokens_per_round=%.2f mean_accepted=%.2f draft_s=%.2f unary_s=%.2f select_s=%.2f "
                    "verify_s=%.2f verify_logits_s=%.2f hist=[%d,%d,%d,%d,%d,%d,%d,%d]\n",
            total.rounds, (double)total.new_tokens / total.rounds, (double)total.accepted / total.rounds,
            total.t_draft, total.t_unary, total.t_select, total.t_verify, total.t_vlogits, total.hist[0],
            total.hist[1], total.hist[2], total.hist[3], total.hist[4], total.hist[5], total.hist[6], total.hist[7]);
  return 0;
}
