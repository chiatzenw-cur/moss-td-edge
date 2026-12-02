# S23+ results (2026-12-01)

## End-to-end: C++ engine on device (first on-phone transcripts)

Engine: `runtime/engine/moss_td_engine.cc` (port's CompiledModel engine + `--threads`), cross-compiled with NDK r29
against `libLiteRt.so` from `com.google.ai.edge.litert:litert:2.1.6`; 4 threads, CPU/XNNPACK, encoder freed after use.
Front end (mel + prompt ids) still computed on host (`scripts/prep_engine_inputs.sh`) and pushed with adb.
Raw tokens/transcripts: `benchmarks/results/s23/`.

| clip | decoder | encoder | prefill (tok) | decode (tok) | tok/s | total | **RTF** | peak RSS | transcript |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| jfk 11 s | q8 ekv2048 | 3.56 s | 1.30 s (227) | 7.12 s (71) | 9.98 | 12.0 s | 1.09 | 2.56 GB | identical text to host |
| **zh 90 s, 3 speakers** | q8 ekv2048 | 9.88 s | 7.03 s (1246) | 38.87 s (369) | 9.49 | 55.8 s | **0.62** | 2.74 GB | **S01/S02/S03**, turns within 0.01 s of reference |
| jfk 11 s | int4-b32 ekv2560 | 4.93 s | 2.37 s (227) | 10.43 s (86) | 8.24 | 17.7 s | 1.61 | **1.92 GB** | same text, one extra segment split |

Notes: the int4 run was on a warm SoC (~59 C) so its latency is pessimistic; rerun cold. The int4 decoder works through the
LiteRT 2.x runtime — only the classic `benchmark_model` crashes on it. Short clips have RTF > 1 because the encoder
always processes a full 30 s chunk.

## Per-signature benchmark (TFLite benchmark_model)

Device: Samsung SM-S916W (S23+), Snapdragon 8 Gen 2 (SM8550), Android 17, 7 GB RAM; CPU features incl. `asimddp i8mm bf16`.
Tool: TFLite nightly `android_aarch64_benchmark_model`, CPU/XNNPACK, random inputs (`input_pos` range-pinned).
Script: `benchmarks/phone_bench.sh [threads] [enc|emb|dec|p128|p1024]`. Weights: HF `Luigi/moss-transcribe-diarize-litert@d900e517`.

| graph / signature | threads | avg latency | tool RSS delta | Exynos 1280 (port README, 8T) | speedup |
| --- | --- | --- | --- | --- | --- |
| encoder q8, one 30 s chunk | 4 | 3.16 s | 0.81 GB | 7.60 s | 2.4x |
| embedder q8 `logits` | 4 | 3.5 ms | 0.31 GB | 10.4 ms | 3.0x |
| decoder q8 ekv2048 `decode` (100 runs, sustained) | 4 | **125 ms** (8.0 tok/s) | 3.13 GB | 859 ms | 6.9x |
| decoder q8 ekv2048 `decode` | 3 | 285 ms | — | | |
| decoder q8 ekv2048 `decode` | 6 | 315 ms | — | | |
| decoder q8 ekv2048 `prefill_128` | 4 | 0.72 s | 2.86 GB | 2.52 s | 3.5x |
| decoder q8 ekv2048 `prefill_1024` | 4 | 7.76 s | 2.94 GB | 13.13 s | 1.7x |
| decoder **int4-b32** ekv2560 (any signature) | 4 | **segfault** | — | — | — |

## Composed estimate: one 90 s window (CPU, q8 decoder, 4 threads)

Counts from the host run on the same audio (1246 prompt tokens, 350 output tokens):

| stage | calc | time |
| --- | --- | --- |
| encoder | 3 chunks x 3.16 s | 9.5 s |
| prefill | 1 x 7.76 + 2 x 0.72 s | 9.2 s |
| decode | 350 x (125 + 3.5) ms | 45.0 s |
| **total** | | **~64 s -> RTF ~0.7** |

This is an estimate (sum of isolated signature latencies), not an end-to-end measurement. Decode is 70% of the time.

## Notes / open issues

- **Real-time on CPU looks reachable** on the S23 without GPU/NPU, if a native engine matches the benchmark tool's per-step cost
  (the C++ engine aliases KV in/out buffers, so it should not add copies).
- **int4-b32 decoder crashes the classic TFLite nightly benchmark tool** (with or without XNNPACK; crash inside the tool binary).
  Likely needs the LiteRT 2.x runtime (CompiledModel / C API) that the port's C++ engine uses. To verify once the engine is cross-compiled.
- **Thread count:** 4 (the big cores: X3 + 2x A715 + ...) is best; 3 and 6 are ~2.3x slower. 6 threads drags in little cores.
  The 3-thread result may be partly thermal (SoC at ~55 C afterwards); recheck with a cooldown.
- **Memory:** decoder process ~2.9-3.1 GB in the tool (weights + f32 KV in + f32 KV out = 2 x 470 MB at ekv2048). The C++ engine's
  shared KV buffer should drop one copy. f16 KV would halve it again (port says ~2x decode cost on x86 — needs on-device check).
- Thermal over 30 min not measured yet.
