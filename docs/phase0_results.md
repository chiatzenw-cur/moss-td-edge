# Phase 0 — host baseline results (2026-12-01)

Host: Ryzen 9 5900HX (8C/16T), WSL2 Ubuntu 24.04 (15 GB), CPU/XNNPACK.
Runtime: upstream port runner (`python -m moss_td.runner --engine compiled --free-encoder`), ai-edge-litert 2.1.6.
Models: `moss_td_encoder_q8` + `moss_td_embedder_q8` + `moss_td_decoder_v2_q4b32_ekv2560` (HF rev `d900e517`).
Raw outputs/logs: `benchmarks/results/host/`.

| clip | threads | encoder | prefill (tokens) | decode (tokens) | decode tok/s | total | RTF | peak RSS | output |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| jfk 11 s | 16 | 6.2 s | 5.9 s (227) | 26.6 s (71) | 2.7 | 48.5 s | 4.4 | 2.56 GB | correct, `[S01]` x3 |
| jfk 11 s (models on ext4) | 16 | 4.8 s | 8.6 s (227) | 35.5 s (71) | 2.0 | 58.7 s | 5.3 | 2.47 GB | same |
| zh first 90 s | 8 | 16.5 s | 39.7 s (1246) | 180.8 s (350) | 1.9 | 253 s | 2.8 | 2.74 GB | **S01/S02/S03 correct**, turns within ±0.02 s of reference |
| zh 5 min (318 s) | 16 | 45.3 s | 115 s (4231) | — (1) | — | 173 s | — | 2.93 GB | **empty** — prompt exceeds KV |

## Findings

1. **Pipeline works end to end on host** with the CPU deployment set; multi-speaker labels and timestamps
   match the reference transcript closely on the 90 s zh clip.
2. **Single-pass length limit.** ekv2560 holds ~90 s max (12.5 audio tok/s + prompt + output tokens). The runner
   does not error — it prefills past the cache and emits 1 token. Our runtime must window long audio and
   fail loudly when a window doesn't fit.
3. **Cross-window speaker linking is missing in the LiteRT build.** `space/windowing.py` windows at 90 s, but its
   speaker embedder (CAM++ via rapidspeech C++) raises `NotImplementedError` in the LiteRT port. Speaker IDs
   therefore reset per window. → our P1 contribution (candidate embedder: litert-community/Speaker-Diarization-LiteRT).
4. **Decode is slow on this host (~0.45 s/token)** vs the port's reported ~10 tok/s on a 32-core Xeon (Python
   compiled engine). Not caused by thread count (8 threads slower than 16) or the /mnt/e filesystem (ext4 copy
   no faster). Open question; to re-check with the C++ engine + `benchmark_model` before drawing conclusions.

## Next

- Build `engine_cpp/moss_td_engine.cc` (host first, then arm64 via NDK) and compare decode tok/s to the Python path.
- Android: install SDK platform-tools + NDK, push models + `benchmark_model` to the S23, run per-signature latencies.
