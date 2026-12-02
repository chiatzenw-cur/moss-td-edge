// Multi-turn audio benchmark for LiteRT-LM .litertlm audio models (e.g. VibeVoice-ASR-Streaming)
// on Android, via the prebuilt LiteRT-LM C API (liblitert-lm.so, v0.19.1 release).
//
//   litertlm_audio_bench --model M.litertlm --backend cpu|gpu --threads 4 \
//       --audio-seconds 90.0 --out transcript.txt w000.wav w001.wav ...
//
// One window wav per conversation turn (the model card's streaming protocol). Greedy decoding.
// Reports init time, per-window latency, total wall, RTF, decode tok/s and peak RSS (VmHWM).
//
// Eval mode: --independent gives every wav a fresh conversation (same engine) and --jsonl F writes one line per
// clip: {"wav":..., "latency_s":..., "response":<model JSON>}. --prompt T adds a text item after the audio
// (Gemma needs an instruction; MOSS-TD's template ignores it). --list F reads wav paths from a file.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <dlfcn.h>

#include "conversation.h"
#include "engine.h"

// liblitert-lm.so (v0.19.1 C API zip) has no DT_SONAME, so Android's linker cannot satisfy the
// versioned-symbol requirement of a direct link. Load it with dlopen and bind by name instead.
// Each API call below goes through a same-named function pointer declared via typeof().
#define API(name) static __typeof__(&name) p_##name
#define BIND(name)                                                   \
  do {                                                               \
    p_##name = (__typeof__(p_##name))dlsym(lib, #name);              \
    if (!p_##name) { fprintf(stderr, "missing %s\n", #name); exit(1); } \
  } while (0)
API(litert_lm_engine_settings_create);
API(litert_lm_engine_settings_set_num_threads);
API(litert_lm_engine_settings_set_audio_num_threads);
API(litert_lm_engine_settings_set_max_num_tokens);
API(litert_lm_engine_settings_set_cache_dir);
API(litert_lm_engine_create);
API(litert_lm_engine_delete);
API(litert_lm_sampler_params_create);
API(litert_lm_sampler_params_set_top_k);
API(litert_lm_session_config_create);
API(litert_lm_session_config_set_sampler_params);
API(litert_lm_session_config_set_max_output_tokens);
API(litert_lm_conversation_config_create);
API(litert_lm_conversation_config_set_session_config);
API(litert_lm_conversation_create);
API(litert_lm_conversation_delete);
API(litert_lm_conversation_send_message);
API(litert_lm_json_response_get_string);
API(litert_lm_json_response_delete);
API(litert_lm_conversation_get_benchmark_info);
API(litert_lm_benchmark_info_get_num_decode_turns);
API(litert_lm_benchmark_info_get_decode_token_count_at);
API(litert_lm_benchmark_info_get_decode_tokens_per_sec_at);
API(litert_lm_benchmark_info_delete);

static void bind_all(const char* path) {
  void* lib = dlopen(path, RTLD_NOW | RTLD_GLOBAL);
  if (!lib) { fprintf(stderr, "dlopen %s: %s\n", path, dlerror()); exit(1); }
  BIND(litert_lm_engine_settings_create);
  BIND(litert_lm_engine_settings_set_num_threads);
  BIND(litert_lm_engine_settings_set_audio_num_threads);
  BIND(litert_lm_engine_settings_set_max_num_tokens);
  BIND(litert_lm_engine_settings_set_cache_dir);
  BIND(litert_lm_engine_create);
  BIND(litert_lm_engine_delete);
  BIND(litert_lm_sampler_params_create);
  BIND(litert_lm_sampler_params_set_top_k);
  BIND(litert_lm_session_config_create);
  BIND(litert_lm_session_config_set_sampler_params);
  BIND(litert_lm_session_config_set_max_output_tokens);
  BIND(litert_lm_conversation_config_create);
  BIND(litert_lm_conversation_config_set_session_config);
  BIND(litert_lm_conversation_create);
  BIND(litert_lm_conversation_delete);
  BIND(litert_lm_conversation_send_message);
  BIND(litert_lm_json_response_get_string);
  BIND(litert_lm_json_response_delete);
  BIND(litert_lm_conversation_get_benchmark_info);
  BIND(litert_lm_benchmark_info_get_num_decode_turns);
  BIND(litert_lm_benchmark_info_get_decode_token_count_at);
  BIND(litert_lm_benchmark_info_get_decode_tokens_per_sec_at);
  BIND(litert_lm_benchmark_info_delete);
}

#define CHECK(expr)                                                         \
  do {                                                                      \
    LiteRtLmStatusCode s_ = (expr);                                         \
    if (s_ != kLiteRtLmStatusOk) {                                          \
      fprintf(stderr, "FATAL %s:%d %s -> %d\n", __FILE__, __LINE__, #expr, \
              (int)s_);                                                     \
      exit(1);                                                              \
    }                                                                       \
  } while (0)

static double now_s(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}

static long vm_hwm_mb(void) {
  FILE* f = fopen("/proc/self/status", "r");
  char line[256];
  long kb = -1;
  while (f && fgets(line, sizeof line, f))
    if (!strncmp(line, "VmHWM:", 6)) kb = atol(line + 6);
  if (f) fclose(f);
  return kb / 1024;
}

// JSON string escape for paths and prompts (quotes, backslashes, control chars).
static void json_esc(char* dst, size_t cap, const char* s) {
  size_t k = 0;
  for (; *s && k + 7 < cap; ++s) {
    unsigned char c = (unsigned char)*s;
    if (c == '"' || c == '\\') { dst[k++] = '\\'; dst[k++] = c; }
    else if (c < 0x20) k += snprintf(dst + k, cap - k, "\\u%04x", c);
    else dst[k++] = c;
  }
  dst[k] = 0;
}

int main(int argc, char** argv) {
  const char *model = NULL, *backend = "cpu", *out_p = NULL, *prompt = NULL, *jsonl_p = NULL, *list_p = NULL;
  int threads = 4, max_tokens = 2048, independent = 0, max_out = 256;
  double audio_s = 0;
  int first_wav = argc;
  for (int i = 1; i < argc; ++i) {
    if (!strcmp(argv[i], "--model")) model = argv[++i];
    else if (!strcmp(argv[i], "--backend")) backend = argv[++i];
    else if (!strcmp(argv[i], "--threads")) threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--max-tokens")) max_tokens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--max-output")) max_out = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--audio-seconds")) audio_s = atof(argv[++i]);
    else if (!strcmp(argv[i], "--out")) out_p = argv[++i];
    else if (!strcmp(argv[i], "--prompt")) prompt = argv[++i];
    else if (!strcmp(argv[i], "--jsonl")) jsonl_p = argv[++i];
    else if (!strcmp(argv[i], "--list")) list_p = argv[++i];
    else if (!strcmp(argv[i], "--independent")) independent = 1;
    else { first_wav = i; break; }
  }
  // Wav list: from --list (one path per line) or the remaining argv.
  char** wavs = argv + first_wav;
  int n_wavs = argc - first_wav;
  if (list_p) {
    FILE* lf = fopen(list_p, "r");
    if (!lf) { fprintf(stderr, "cannot open %s\n", list_p); return 2; }
    int cap = 64;
    wavs = malloc(cap * sizeof *wavs);
    n_wavs = 0;
    char line[1024];
    while (fgets(line, sizeof line, lf)) {
      line[strcspn(line, "\r\n")] = 0;
      if (!*line) continue;
      if (n_wavs == cap) wavs = realloc(wavs, (cap *= 2) * sizeof *wavs);
      wavs[n_wavs++] = strdup(line);
    }
    fclose(lf);
  }
  if (!model || n_wavs <= 0) {
    fprintf(stderr, "usage: %s --model M --backend cpu|gpu [--threads N] [--audio-seconds S] [--out F] w*.wav\n", argv[0]);
    return 2;
  }

  bind_all(getenv("LITERT_LM_LIB") ? getenv("LITERT_LM_LIB") : "./liblitert-lm.so");
  double t0 = now_s();
  LiteRtLmEngineSettings* es;
  CHECK(p_litert_lm_engine_settings_create(model, backend, NULL, "cpu", &es));
  CHECK(p_litert_lm_engine_settings_set_num_threads(es, threads));
  CHECK(p_litert_lm_engine_settings_set_audio_num_threads(es, threads));
  CHECK(p_litert_lm_engine_settings_set_max_num_tokens(es, max_tokens));
  CHECK(p_litert_lm_engine_settings_set_cache_dir(es, "/data/local/tmp/vv/cache"));
  LiteRtLmEngine* engine;
  CHECK(p_litert_lm_engine_create(es, &engine));

  LiteRtLmSamplerParams* sp;
  CHECK(p_litert_lm_sampler_params_create(kLiteRtLmSamplerTypeTopK, &sp));
  CHECK(p_litert_lm_sampler_params_set_top_k(sp, 1));  // greedy: type 3 is UNIMPLEMENTED in v0.19.1
  LiteRtLmSessionConfig* sc;
  CHECK(p_litert_lm_session_config_create(&sc));
  if (getenv("FORCE_SAMPLER")) CHECK(p_litert_lm_session_config_set_sampler_params(sc, sp));  // default: model metadata sampler (type 1/3 UNIMPLEMENTED on CPU in v0.19.1)
  CHECK(p_litert_lm_session_config_set_max_output_tokens(sc, max_out));
  LiteRtLmConversationConfig* cc;
  CHECK(p_litert_lm_conversation_config_create(&cc));
  CHECK(p_litert_lm_conversation_config_set_session_config(cc, sc));
  LiteRtLmConversation* conv;
  CHECK(p_litert_lm_conversation_create(engine, cc, &conv));
  double init_s = now_s() - t0;
  fprintf(stderr, "[init] %.2f s  VmHWM=%ld MB\n", init_s, vm_hwm_mb());

  FILE* out = out_p ? fopen(out_p, "w") : NULL;
  FILE* jl = jsonl_p ? fopen(jsonl_p, "w") : NULL;
  char ptxt[2048] = "";
  if (prompt) {
    char pe[1536];
    json_esc(pe, sizeof pe, prompt);
    snprintf(ptxt, sizeof ptxt, ",{\"type\":\"text\",\"text\":\"%s\"}", pe);
  }
  double t_run = now_s(), worst = 0;
  int n = n_wavs;
  for (int i = 0; i < n_wavs; ++i) {
    if (independent && i > 0) {  // fresh context per clip; engine (weights, caches) is reused
      p_litert_lm_conversation_delete(conv);
      CHECK(p_litert_lm_conversation_create(engine, cc, &conv));
    }
    char path[1024], msg[4096];
    json_esc(path, sizeof path, wavs[i]);
    snprintf(msg, sizeof msg,
             "{\"role\":\"user\",\"content\":[{\"type\":\"audio\",\"path\":\"%s\"}%s]}", path, ptxt);
    double tw = now_s();
    LiteRtLmJsonResponse* resp;
    LiteRtLmStatusCode st = p_litert_lm_conversation_send_message(conv, msg, NULL, NULL, &resp);
    double dt = now_s() - tw;
    if (st != kLiteRtLmStatusOk) {  // keep going in eval mode; record the failure
      fprintf(stderr, "[win %3d] FAILED status %d  %s\n", i, (int)st, wavs[i]);
      if (jl) fprintf(jl, "{\"wav\":\"%s\",\"latency_s\":%.3f,\"error\":%d}\n", path, dt, (int)st);
      if (!independent) exit(1);
      continue;
    }
    if (dt > worst) worst = dt;
    const char* js = NULL;
    CHECK(p_litert_lm_json_response_get_string(resp, &js));
    fprintf(stderr, "[win %3d] %.3f s  %s\n", i, dt, js);
    if (out) fprintf(out, "%s\n", js);
    if (jl) {
      fprintf(jl, "{\"wav\":\"%s\",\"latency_s\":%.3f,\"response\":%s}\n", path, dt, js);
      fflush(jl);
    }
    p_litert_lm_json_response_delete(resp);
  }
  double run_s = now_s() - t_run;
  if (jl) fclose(jl);

  // Per-turn decode stats.
  LiteRtLmBenchmarkInfo* bi = NULL;
  size_t dec_tokens = 0;
  double dec_time = 0;
  if (p_litert_lm_conversation_get_benchmark_info(conv, &bi) == kLiteRtLmStatusOk && bi) {
    size_t turns = 0;
    p_litert_lm_benchmark_info_get_num_decode_turns(bi, &turns);
    for (size_t k = 0; k < turns; ++k) {
      size_t c = 0;
      double r = 0;
      p_litert_lm_benchmark_info_get_decode_token_count_at(bi, k, &c);
      p_litert_lm_benchmark_info_get_decode_tokens_per_sec_at(bi, k, &r);
      dec_tokens += c;
      if (r > 0) dec_time += c / r;
    }
    p_litert_lm_benchmark_info_delete(bi);
  }
  printf("STATS backend=%s threads=%d windows=%d init_s=%.2f run_s=%.2f "
         "mean_win_s=%.3f worst_win_s=%.3f audio_s=%.1f rtf=%.3f "
         "decode_tokens=%zu decode_tok_s=%.2f peak_rss_mb=%ld\n",
         backend, threads, n, init_s, run_s, run_s / n, worst, audio_s,
         audio_s > 0 ? run_s / audio_s : -1.0, dec_tokens,
         dec_time > 0 ? dec_tokens / dec_time : -1.0, vm_hwm_mb());
  if (out) fclose(out);
  p_litert_lm_conversation_delete(conv);
  p_litert_lm_engine_delete(engine);
  return 0;
}
