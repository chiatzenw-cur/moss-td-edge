# Metrics ledger: every stage, before -> after

One row per change, numbers as measured on the Samsung S23+ (SM8550) unless noted. Keep adding rows; this is the
source for the final write-up (`docs/linkedin_story.md`). "Same output" means the transcript text is identical.
Long-audio speaker-attribution rows use full-context model output as the reference; the meeting section uses human labels.

## C++ engine (our runtime)

| date | stage / change | metric | before | after | how measured | evidence |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-11 | Port runs on S23 (q8, CPU 4 thr) | 90 s zh, 3 speakers, RTF | — | 0.62 | engine e2e | `docs/s23_benchmark.md` |
| 2026-11 | Profiling: where time goes (90 s) | decode share of total | — | 70% (38.9 s of 56 s) | per-stage timers | `docs/decision_log.md` |
| 2026-11 | XNNPACK weight cache | peak RSS | ~2x | halved | /proc VmHWM | `docs/decision_log.md` |
| 2026-11 | DFlash v1 -> v2 drafter | Mandarin tokens the drafter can produce | 95.4% (48k vocab) | 100% | vocab coverage | `conversion/spec/vocab_coverage.py` |
| 2026-11 | Draft cache head-major + GQA folding | draft call latency | 680 ms | 23.6 ms | on-device profile | `docs/spec_decode_results.md` |
| 2026-11 | Speculative decoding (DFlash2, lossless) | decode tok/s, 90 s zh, q8 | 8.8 | 18.6 (int4: 19.4) | engine, greedy-identical | `docs/spec_decode_results.md` |
| 2026-11 | Speculative decoding | jfk speed-up | 1x | 3.5x | engine | `docs/spec_decode_results.md` |
| 2026-11 | Native C++ front end (fully on device) | 90 s zh RTF | 0.62 | 0.38 (34.4 s), same output | engine e2e | `benchmarks/results/s23/zh90s_e2e.txt` |
| 2026-12 | Long audio: windows + speaker linking | speaker attribution, 5 min / 16 min zh / 17.5 min en | 0.22-0.65 (no linking) | 1.000-0.993 / 0.995 / 0.957 | vs full-context model | `docs/long_audio_results.md` |
| 2026-12 | Long audio | RTF 5 min / 16 min | — | 0.43 / 0.66-0.77 (thermal) | engine e2e | `docs/long_audio_results.md` |
| 2026-12 | Competitor: VibeVoice-ASR-Streaming-1.5B | 90 s zh RTF / speakers found | — | 0.53 / 1 ("Speaker 0" for all 3) | LiteRT-LM C API | `benchmarks/results/s23/vibevoice/` |

## `.litertlm` in Google's stock LiteRT-LM runtime / AI Edge Gallery

| date | stage / change | metric | before | after | how measured | evidence |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-02 | v1: first `.litertlm` (w8 encoder) | jfk 11 s / zh 30 s wall, peak RSS | — | 19.0 s (RTF 1.73) / 22.2 s (RTF 0.74), 2.17 GB | LiteRT-LM C API, CPU 4 thr | `docs/litertlm_design.md` |
| 2026-12-02 | Weight-only int8 encoder (vs dynamic int8) | encoder feature cosine (mean) | 0.95-0.97 | 0.9994-0.9998 | host, vs reference path | `verify_encoder_tflite.py` |
| 2026-12-03 | Weights kept in each section (Gallery runtime 0.18) | loads in Gallery 1.0.23 | fails (`tflite_weights:tf_lite_embedder`) | loads, 1100 MB (was 944) | Gallery import | `docs/litertlm_design.md` |
| 2026-12-03 | Runs in stock Gallery, Audio Scribe | 4.6 s clip: TTFT / decode / RAM | — | 13.8 s / 25.4 tok/s / 3.25 GB | Gallery stats panel | `s23/litertlm/gallery_audio_scribe.png` |
| 2026-12-03 | Profile: v1 encoder per call | encoder latency (30 s window) | — | 10.9 s (F32 GEMM 6.8 s, attention 1.7 s, 26 EXP off-XNNPACK 0.45 s) | benchmark_model op profile | `benchmarks/phone_lm_encoder.sh` |
| 2026-12-03 | GELU rebuilt from XNNPACK-supported ops (same 5e-7 accuracy) | XNNPACK partitions / encoder latency (w8) | 61 / 10.9 s | 9 / 10.2 s | benchmark_model | `benchmarks/phone_lm_encoder.sh` |
| 2026-12-03 | Found: converter folded the "runtime zero", so the FFT/mel front end was being int8-quantized | q8 encoder cosine (mean) | 0.95-0.97 | 0.998-0.999 | host, vs reference | `verify_encoder_tflite.py` |
| 2026-12-03 | v2: dynamic int8 encoder with float front end | encoder latency (30 s window) | 10.9 s | 3.9-4.1 s (2.7x) | benchmark_model | `benchmarks/phone_lm_encoder.sh` |
| 2026-12-03 | v2 end to end | jfk 11 s wall / RTF | 19.0 s / 1.73 | **8.0 s / 0.73**, same output | LiteRT-LM C API, CPU 4 thr | `s23/litertlm/v2_jfk16k_cpu.txt` |
| 2026-12-03 | v2 end to end | zh 30 s wall / RTF | 22.2 s / 0.74 | **9.1 s / 0.30**, same output | LiteRT-LM C API, CPU 4 thr | `s23/litertlm/v2_zh_first30s_cpu.txt` |
| 2026-12-03 | v2 end to end | peak RSS (jfk) | 2.08 GB | 1.57 GB | VmHWM | `s23/litertlm/` |
| 2026-12-03 | v2 in stock Gallery, Audio Scribe (26.3 s, 5-speaker meeting cut) | TTFT / decode / RAM | v1: 13.8 s / 25.4 tok/s / 3.25 GB (4.6 s clip; encoder runs a full 30 s window either way) | **8.1 s / 21.5 tok/s / 1.69 GB**, 16.1 s total, 5/5 speakers | Gallery live metrics | `s23/litertlm/gallery/` |
| 2026-12-03 | Gemma-4-E4B-it in the same Gallery task (Gallery default: GPU), same clip | RAM / app survival | — | 4.06 GB; Gallery killed by Android `LOW_MEMORY` twice (after load; after answering), phone in normal use | `dumpsys activity exit-info` | `s23/litertlm/gallery/README.md` |

## Head-to-head vs Google's Gallery audio models (same phone, same LiteRT-LM runtime, FLEURS 100+100 clips)

| date | system | Mandarin CER (median clip) | English WER (median clip) | s / clip zh / en | peak RAM | size | evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-03 | **MOSS-TD Edge v2** | **4.9% (2.0%)** | **7.2% (4.2%)** | 9.7 / 10.1 | **1.46 GB** | **1.1 GB** | `docs/asr_head_to_head.md` |
| 2026-12-03 | Gemma-4-E4B-it | 15.0% (10.3%) | 10.0% (7.3%) | 9.3 / 8.6 | 2.8-2.9 GB | 3.7 GB | `s23/asr/` |
| 2026-12-03 | Gemma-3n-E2B-it | 31.4% (15.7%) | 10.1% (7.4%) | 9.1 / 8.5 | 2.9 GB | 3.7 GB | `s23/asr/` |

Normalized scores (numerals, glosses, Whisper EN normalizer; raw in the doc). Gemma used its shipped default sampler.

## Multi-speaker meetings vs human labels (C++ engine, whole meetings on the phone)

| date | set | metric | result | how measured | evidence |
| --- | --- | --- | --- | --- | --- |
| 2026-12-03 | AMI en, 4 meetings, 92 min | DER (missed / false alarm / confusion) | **24.8%** (missed is nearly all of it; confusion 0.4-3.2% per meeting) | pyannote.metrics, ±0.25 s collar, overlap scored | `docs/diarization_results.md` |
| 2026-12-03 | AMI en | cpWER / WER ignoring speakers | **24.2% / 23.2%** | min-permutation over speakers | `s23/diar/summary.jsonl` |
| 2026-12-03 | AMI en | RTF / peak RAM | 0.54-0.81 (thermal) / ~2.1 GB | engine e2e | `s23/diar/ami_*.log` |
| 2026-12-03 | AMI en | found: windows that stop mid-segment | 7 of 26 windows in EN2002a, 5.5% of audio untranscribed; cause: output hits the 2,048-token decoder context | `diar_analyze.py` | `s23/diar/ami_analysis.txt` |
| 2026-12-03 | **Fix: resume window at last closed timestamp** | EN2002a untranscribed / DER / cpWER / RTF | 117 s / 32.4% / 29.5% / 0.81 -> **0 s / 28.2% / 25.8% / 0.84** | engine rerun, same phone | `s23/diar/resume/` |
| 2026-12-03 | Fix: resume (pooled AMI, 4 meetings) | DER / cpWER / WER ignoring speakers | 24.8% / 24.2% / 23.2% -> **22.8% / 22.2% / 21.2%** | EN2002a rerun, others unchanged | `docs/diarization_results.md` |
| 2026-12-03 | Fix: resume, AISHELL-4 large room | untranscribed / CER / DER / confusion | 35 s / 22.4% / 19.1% / 10.1% -> **0 s / 21.6%** / 20.3% / 12.0% (linking noise from shifted windows) | engine rerun | `s23/diar/resume/` |
| 2026-12-03 | Fix: resume (pooled AISHELL-4) | DER / cpCER / CER | 10.4% / 25.7% / 14.5% -> 10.7% / 26.3% / 14.3% | L rerun, others unchanged | `docs/diarization_results.md` |
| 2026-12-03 | Attempted: speaker-linking retune (30+ settings, offline replay) | large-room confusion; oracle-linking bound | no setting helps without hurting others (kept); oracle 10.1% -> 2.6% = embedding-limited | `relink.py` | `docs/diarization_results.md` |
| 2026-12-03 | AISHELL-4 zh far-field, 4 meetings, 154 min | DER | **10.4%** (small/medium rooms 5.5-9.2%; large room 19.1%) | same | `docs/diarization_results.md` |
| 2026-12-03 | AISHELL-4 zh | cpCER / CER ignoring speakers | **25.7% / 14.5%** (best meeting 9.9% / 6.9%) | same | `s23/diar/summary.jsonl` |
| 2026-12-03 | AISHELL-4 zh | RTF / peak RAM | 0.59-0.77 / ~2.1 GB | engine e2e | `s23/diar/aishell4_*.log` |
| 2026-12-03 | AISHELL-4 zh | found: large room over-splits speakers | 6 real -> 11 labels, confusion 10% (fixed 0.50 threshold) | DER parts | `s23/diar/aishell4_analysis.txt` |

## Pending rows
- Better speaker embedding for far-field rooms (linking is embedding-limited; oracle bound 2.6% confusion).
