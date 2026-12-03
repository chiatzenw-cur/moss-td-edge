# Decision log

Engineering choices for MOSS-TD Edge, with the evidence behind each. Newest last. All dates 2026-12-01 unless noted.
Numbers link back to `docs/phase0_results.md`, `docs/s23_benchmark.md`, `docs/competitive_landscape.md`.

---

### D1. Build on the existing LiteRT port instead of converting from scratch
- **Alternatives:** write our own export of MOSS-TD to LiteRT; use GGUF / moss-transcribe.cpp; ONNX.
- **Why:** `vieenrose/LiteRT@moss-td-port` (HF: `Luigi/moss-transcribe-diarize-litert`) already had a byte-identical f32
  pipeline vs official PyTorch, q8/int4 variants, and a C++ CompiledModel engine with shared KV buffers. Re-deriving that
  would cost weeks and prove nothing new.
- **Consequence:** our contribution has to be *beyond* the port: on-device bring-up, measurement, speed, streaming.

### D2. Host baseline first (WSL, Python runner), then the phone
- **Evidence:** host run reproduced a 3-speaker transcript (S01/S02/S03, turns within 0.02 s of reference) — the models work.
- **Found:** the 5-min clip produced an **empty transcript, silently**: 4,231 prompt tokens > the 2,560-slot KV cache.
  One pass holds ~90 s. → any product needs windowing, and the engine must fail loudly.
- **Found:** decode on this laptop was ~2 tok/s via Python; not thread count, not the filesystem. Host numbers are not
  predictive of the phone — measure on device.

### D3. Measure per-graph latency on the S23 before writing engine code
- **Why:** cheapest way to know if CPU is enough or GPU/NPU is mandatory.
- **Evidence (benchmark_model, 4 threads):** encoder 3.16 s / 30 s chunk; q8 decode **125 ms/token** (6.9x the Exynos 1280
  numbers in the port's README); 4 threads beat 3 and 6 (6 pulls in little cores).
- **Found:** the int4 decoder crashes the classic TFLite `benchmark_model` (with or without XNNPACK). Not a model bug — it
  runs fine through the LiteRT 2.x runtime (D4).
- **Decision:** CPU-only is viable; GPU/NPU deferred.

### D4. Cross-compile the port's C++ engine against Google's prebuilt LiteRT (no Bazel)
- **How:** NDK r29 + `libLiteRt.so` from Maven `com.google.ai.edge.litert:litert:2.1.6` + C API headers from the port.
- **Fix we had to make:** the engine never set a thread count (runtime picks too few). The prebuilt `.so` does not export
  the `Lrt*CpuOptions` helpers, so the engine now builds their wire format itself (TOML `num_threads = N` under the
  `"xnnpack"` opaque-options id). → `runtime/engine/moss_td_engine.cc --threads`.
- **Result — first on-phone transcript:** 90 s, 3-speaker Mandarin clip, **RTF 0.62** (55.8 s), 2.74 GB peak, S01/S02/S03
  correct. int4 decoder: 1.92 GB peak, same text. Front end (mel + prompt ids) still on host.

### D5. Gallery route: fork + custom task now, `.litertlm` later; no upstream PR yet
- **Found:** Gallery only loads models via a Google-curated allowlist running LiteRT-LM; Gallery **and** LiteRT-LM both say
  they are not accepting code contributions yet.
- **Found:** LiteRT-LM `omni/speech2text` already hosts Whisper/Qwen3-ASR sessions; Qwen3-ASR (Whisper-style mel + audio
  encoder + 28-layer Qwen3) is the template for a MOSS-TD `.litertlm`. Missing piece: time markers inside the audio span.
- **Decision:** Gallery CustomTask in our fork for the demo; MOSS-TD `.litertlm` + omni session as a later contribution;
  upstream via issues (Gallery #299) until PRs open.

### D6. Compare against the nearest competitor on the same phone and clip
- **Competitor:** `litert-community/VibeVoice-ASR-Streaming-1.5B` (speaker-attributed ASR, `.litertlm`).
- **Method:** its model card's streaming protocol (24 kHz, 3.467 s windows, 2.933 s hop, multi-turn), our C driver on the
  LiteRT-LM v0.19.1 Android C API (`benchmarks/competitors/litertlm_audio_bench.c`). Workarounds: library has no SONAME
  (load via `dlopen`); greedy/top-k sampler overrides UNIMPLEMENTED (use the file's default sampler).
- **Result (90 s Mandarin, 3 speakers):** VibeVoice CPU RTF 0.53 / GPU 0.62 (1.3 GB), but **labelled everyone
  `Speaker 0`** and garbled domain words (本院委员 -> "本幼儿园", 立法院 -> "以法院"); no timestamps. MOSS-TD: 3 speakers,
  timestamps, clean text, RTF 0.62. English 1-speaker clip: both correct.
- **Limits (stated, not hidden):** one clip per language; the shipped reference transcript is MOSS-TD f32 output, so no
  CER is claimed. A human-labelled benchmark (AISHELL-4 / AMI) is still to do.

### D7. "RTF < 1" is not "live": the real problem is latency, and decode has a fixed per-step cost
- **Observation:** RTF 0.62 means throughput keeps up, but no text appears until a whole 90 s window is processed.
  VibeVoice shows text every ~1.5 s. Live captions need short windows to be cheap.
- **Breakdown (90 s, S23):** encoder 9.9 s, prefill 7.0 s, **decode 38.9 s (70%)**.
- **Key measurement:** `prefill_128` costs 0.72 s = ~5.8 decode steps for 128 tokens. Pushing more tokens through one
  pass is almost free → each decode step pays a large **fixed** cost.
- **Hypothesis (not yet confirmed):** fixed-shape graphs read the whole f32 KV cache (~470 MB at 2,048 slots) plus ~435 MB
  of q8 weights every step. Test: export decoders at KV 512/1024/2048 and f16 KV, time decode on the S23.

### D8. No distillation now; speculative decoding with the published DFlash drafter instead
- **Rejected for now:** distillation / further QAT — needs a dataset, GPU weeks, and targets a speed gap we did not have.
- **Chosen:** speculative decoding, because it attacks exactly the fixed per-step cost from D7: verify 8 tokens for about
  the price of one step.
- **Draft source:** `wilsonzheng0327/MOSS-Transcribe-Diarize-dflash` (Apache-2.0): 5 Qwen3 layers on MOSS-TD's hidden
  states (layers 2/14/25), block of 8 (7 proposals), trained on MOSS-TD's own outputs incl. timestamps and speaker tags;
  simulated acceptance ~5 tokens/round (zh ~5.5). Served by default in sglang-omni (GPU) — we port weights + algorithm,
  not the CUDA code. Start with v1 (48k-vocab head, simpler); DFlash2 (selector + convs) later.
- **Expected (estimate):** ~25 tok/s vs ~10 → 90 s clip ~30 s (RTF ~0.35). Unknown: acceptance with our int8/int4 target.
- **Plan:** PyTorch host prototype (must be byte-identical to greedy) -> decoder export with aux hidden states + `verify_8`
  signature -> draft export -> C++ spec loop -> S23 measurement.

### D9. Prototype first on host; choose DFlash2 over v1 for the phone
- **Result:** both drafts are lossless (byte-identical to greedy) on both clips. Target passes: jfk 70 -> 11-12;
  zh 90 s 368 -> 89-95 (details: `docs/spec_decode_results.md`).
- **Found:** v1's 48k draft vocabulary cannot emit 4.6% of the Mandarin transcript's tokens — common legislative words
  merged into single BPE tokens. DFlash2 (full vocab) gets 4.13 vs 3.87 tokens/round on that clip.
- **Found:** remaining misses are mostly BPE segmentation and homophone/proper-name errors, not timestamps (10/76)
  or speaker tags (0/76). The legislative clip is harder than the card's conversational test sets.
- **Decision:** port DFlash2. Its full-vocab head is the target's tied embedding, which the exported embedder already
  computes (`logits` signature) — reuse it; run the rank-256 selector in C++.

### D10. Export design for on-device speculation (2026-12-01)
- Decoder: port's `MossDecoderBody` + `aux` output (hidden states entering layers 2/14/25) + `verify_8` signature.
- Embedder: + `logits_8` (the draft's full-vocab unary head = tied embedding; no 155 MB duplicate).
- Draft: own context KV cache (5 layers) fed by `ctx_128/ctx_1024` during prefill and 8 rows per round in `propose`.
- Selector greedy walk in C++ over fp16 mmap'd codebooks (sequential, tiny).
- Verified: exported f32 graphs reproduce the PyTorch prototype exactly (same rounds, same acceptance histogram);
  q8 graphs lossless vs q8 greedy on host (jfk, zh90s).
- Tooling note: litert-torch 0.9.1's `lora.py` imports TF's TFLite schema; a 2-file shim to ai-edge-litert's identical
  schema module avoids installing TensorFlow.

### D11. Memory is the binding constraint on a 7 GB phone -> XNNPACK weight cache (2026-12-02)
- **Found:** with apps open the S23+ has ~2.3-2.7 GB available. q8 runs peaked at 2.6-2.9 GB -> zram thrash
  (load avg 25-36, lmkd kills, USB drops); spec decode took 272.8 s and greedy also slowed.
- **Fix:** `--weight-cache` (LiteRT CPU option `weight_cache_file_path`): XNNPACK's packed weights live in a
  file-backed mmap instead of anonymous memory. q8 greedy peak 2588 -> **1365 MB** at the same or better speed.
- Benchmark hygiene adopted: reboot to a clean state, settle gate (SoC < 45 C, load1 < 3) before every run,
  runs detached with nohup so USB drops don't kill them.

### D12. Draft attention must not touch the whole cache per layer (2026-12-02)
- **Found (op profile):** first draft export spent 108 of 213 ms (51%) in Copy/Transpose/Broadcast, which move data and do no math — attention
  repeat_interleaved the 2048-slot cache to 16 heads and concatenated it with the block, in every layer.
- **Fix:** head-major (transposed) cache layout, fold the 2 query heads per KV head into rows, score context and block
  separately, concatenate only scores. propose 213 -> 23.6 ms; spec decode 77.7 -> 19.8 s on the 90 s clip.
- **Result:** 2.12x (q8) / 2.23x (int4) faster decode, byte-identical tokens; RTF 0.67 -> 0.45 (q8), 0.42 (int4).

### D13. Native front end without a tokenizer on the device (2026-12-02)
- **Insight:** the prompt text never changes; only the audio span (placeholders + time-marker digits every 5 s) varies.
  So input tokenization = precomputed `before`/`after` ids + digit ids; output = byte-level id -> bytes table.
  No BPE implementation, no JSON parser, 1.6 MB of assets (`conversion/frontend/export_frontend_assets.py`, which
  self-checks against the reference prompt builder and `tokenizer.decode`).
- **Mel:** direct real DFT (n_fft 400 is not a power of 2) with precomputed twiddles; 0.68 s for 90 s on the phone —
  fast enough; an FFT is an easy later win if needed.
- **Result:** WAV -> transcript fully on the S23+: 90 s, 3 speakers in 34.4 s (RTF 0.38), lossless vs greedy.

### D14. Long audio: reuse the port's validated linking design, swap the embedder, tune offline (2026-12-02)
- **Design kept from the moss-td Space** (developed on AMI/zh sweeps there): 90 s pause-cut windows, units =
  (window, local speaker) with pooled audio, constrained agglomerative clustering with a soft cannot-link penalty.
  Their notes: this beat greedy running-mean linking (68% -> 99% speaker accuracy).
- **Embedder swapped** CAM++ (rapidspeech C++, not available in the LiteRT port) -> WeSpeaker ResNet34 LiteRT
  (13 MB). Kaldi fbank re-implemented in C++; embedding cosine 1.000000 vs the torchaudio reference.
- **Threshold tuned offline:** the engine dumps unit embeddings; a Python port of the clustering sweeps thresholds
  against reference speaker labels. 0.50 is best on all four clips (5-17.5 min, 3-6 speakers): accuracy
  0.957-1.000 vs 0.219-0.652 without linking. Details: `docs/long_audio_results.md`.
- **Found:** sustained runs throttle (RTF 0.43 at 5 min -> 0.66-0.77 at 16 min); embedding is 5-8% of total.
