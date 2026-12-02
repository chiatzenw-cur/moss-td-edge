# Long audio: windowing + cross-window speaker linking (S23+, 2026-12-02)

Pipeline (all on device, `runtime/engine/moss_td_engine.cc --wav ... --speaker ...`):
1. **Windowing** — ~90 s windows cut at the quietest 0.4 s inside the last 12 s (port's `pause_cut`); each window runs
   native front end -> encoder -> prefill -> DFlash2 speculative decode; timestamps offset by the window start.
2. **Units** — one per (window, window-local speaker); pooled audio up to 30 s (segments capped at 12 s / next start).
3. **Embeddings** — WeSpeaker ResNet34 (`litert-community/Speaker-Diarization-LiteRT`, 13 MB fp16) on Kaldi fbank
   (native C++, cosine 1.000000 vs torchaudio reference), mean of normalized 5.015 s pieces.
4. **Linking** — port of the moss-td Space's constrained agglomerative clustering: same-window different-local units
   get a 0.35 similarity penalty (soft cannot-link), clusters < 8 s folded into the nearest allowed big cluster,
   global IDs renumbered by first appearance. Threshold 0.50.

Raw: `benchmarks/results/s23/long/` (`*_units.json` = segments + unit embeddings, `*.txt` = transcripts, logs).
Scoring: `benchmarks/eval_speaker_linking.py` (time-weighted speaker accuracy with optimal 1:1 mapping + threshold sweep
re-clustering the dumped embeddings with a Python port of the C++ clustering).

## Speaker attribution

| clip | ref speakers | windows | no linking | **linked (0.50)** | speakers found |
| --- | --- | --- | --- | --- | --- |
| golden_zh_5min (318 s) | 3 | 4 | 0.603 | **1.000** | 3 |
| golden_en_5min (300 s) | 3 | 4 | 0.652 | **0.993** | 3 |
| stage2_zh_16min (960 s) | 6 | 12 | 0.463 | **0.995** | 5 (missed one 1-segment speaker) |
| stage2_en_16min (1049 s) | 4 | 13 | 0.219 | **0.957** | 6 (two extra clusters) |

Threshold sweep: zh_16min collapses speakers below 0.50 (2-4 clusters, 0.45-0.76); en_16min over-splits above 0.55.
0.50 is the only value best on all four clips.

**Caveat:** the reference transcripts are the official full-precision model's output over the whole recording in one
pass (the port's "golden"/"stage2" files), not human labels. This measures agreement with the full-context model; a
human-labelled DER benchmark (AISHELL-4 / AMI) is still to do.

## Throughput (q8, speculative, weight cache)

| clip | audio | total | RTF | decode tok/s | speaker linking | peak RSS |
| --- | --- | --- | --- | --- | --- | --- |
| zh 5 min | 318 s | 136.8 s | 0.43 | 22.2 | 8.3 s | 2.05 GB |
| en 5 min | 300 s | 132.6 s | 0.44 | 28.6 | 12.5 s | 2.11 GB |
| zh 16 min | 960 s | 632.3 s | 0.66 | 23.5 | 35.9 s | 2.09 GB |
| en 17.5 min | 1049 s | 803.5 s | 0.77 | 22.6 | 64.1 s | 2.06 GB |

- **Thermal throttling** shows up from the 3rd window of a sustained run: encoder 11 -> 16.5 s per window, prefill
  7.5 -> 12 s. Decode stays ~23 tok/s. Sustained RTF 0.66-0.77 vs 0.43 on 5-minute clips.
- **Speaker embedding cost** (36-64 s on 16 min) is the naive-DFT fbank + up to 6 pieces per unit — easy to cut.
- Speculation on long runs: 4.1 tokens/round (zh legislative 5 min) to 5.6-5.7 (16 min clips).
