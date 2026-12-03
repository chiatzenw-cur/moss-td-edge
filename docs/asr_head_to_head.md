# MOSS-TD Edge vs Google's Gemma audio models, on the same phone and runtime (2026-12-03)

**Question:** on a Samsung S23+, inside Google's own on-device stack, how does our 1.1 GB MOSS-TD `.litertlm` compare with
the models Google AI Edge Gallery offers for its Audio Scribe task?

## Result

| model (file) | size | Mandarin CER | median clip CER | English WER | median clip WER | s / clip (zh / en) | peak RAM | speakers + timestamps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **MOSS-TD Edge v2** (ours) | **1.1 GB** | **4.9%** | **2.0%** | **7.2%** | **4.2%** | 9.7 / 10.1 | **1.46 GB** | **yes** |
| Gemma-4-E4B-it | 3.7 GB | 15.0% | 10.3% | 10.0% | 7.3% | 9.3 / 8.6 | 2.8-2.9 GB | no |
| Gemma-3n-E2B-it (int4) | 3.7 GB | 31.4% | 15.7% | 10.1% | 7.4% | 9.1 / 8.5 | 2.9 GB | no |

- MOSS-TD has the lowest error rate in both languages: about **3x fewer character errors than Gemma-4 in Mandarin**
  (6x fewer than Gemma-3n) and **~28% fewer word errors in English**, with **half the RAM** and **a third of the
  download**, while also producing speaker labels and segment timestamps.
- Speed per clip is about the same (MOSS-TD 5-18% slower per clip, partly because it emits more tokens: a speaker tag
  and start/end timestamps per segment). All three run faster than real time on this set (RTF 0.73-0.96, sustained,
  phone at 55-62 C).
- Runaway outputs (more errors than reference units, e.g. "永远永远永远..."): MOSS-TD 0, Gemma-4 1, Gemma-3n 1 (Mandarin).
- MOSS-TD's two runs (one overlapped the Gemma downloads) gave identical transcripts; timing is from the clean rerun.

## Setup (identical for every model)
- **Data:** FLEURS test (google/fleurs, CC-BY-4.0, human transcripts), 100 clips each for `cmn_hans_cn` (20.7 min,
  mean 12.4 s) and `en_us` (17.6 min, mean 10.5 s); one recording per sentence, <= 29.5 s, first 100 by id.
  `benchmarks/eval/fleurs_prep.py`.
- **Device / runtime:** Samsung S23+ (SM8550), LiteRT-LM v0.19.1 Android C API, CPU backend, 4 threads; a fresh
  conversation per clip, same engine; prompt "Transcribe this audio verbatim. Output only the transcription."
  (MOSS-TD's template ignores it and uses its trained instruction). Gemma files are the ones Gallery downloads, read in
  place. Runs one model at a time, each language starting after a cool-down to < 42 C.
  `benchmarks/phone_asr_matrix.sh`, driver `benchmarks/competitors/litertlm_audio_bench.c`.
- **Decoding:** MOSS-TD greedy (its metadata has no sampler). Gemma: its own default sampler as shipped (what a Gallery
  user gets); this C API build rejects a forced TopK/greedy sampler on CPU (`Sampler type: 1 not implemented yet`).
- **Scoring:** corpus CER (zh) / WER (en), `benchmarks/eval/score_asr.py`. Same normalization for every system:
  MOSS-TD's `[time]`/`[Sxx]` tags removed, NFKC, lowercase, punctuation removed, Traditional -> Simplified; plus for zh
  Chinese numerals -> digits (cn2an) and the reference's parenthesized Latin glosses removed ("埃德·戴维 (Ed Davey)",
  not spoken), for en Whisper's EnglishTextNormalizer. Raw (un-normalized) numbers are in the table below.

| run | raw CER/WER | normalized | clip median | latency mean / p50 | RTF |
| --- | --- | --- | --- | --- | --- |
| MOSS-TD zh | 9.87% | 4.92% | 2.0% | 9.73 / 9.46 s | 0.784 |
| Gemma-4-E4B zh | 17.47% | 15.04% | 10.3% | 9.29 / 8.89 s | 0.748 |
| Gemma-3n-E2B zh | 33.71% | 31.42% | 15.7% | 9.06 / 8.43 s | 0.730 |
| MOSS-TD en | 7.80% | 7.15% | 4.2% | 10.12 / 9.91 s | 0.961 |
| Gemma-4-E4B en | 8.91% | 9.97% | 7.3% | 8.60 / 8.59 s | 0.816 |
| Gemma-3n-E2B en | 9.04% | 10.10% | 7.4% | 8.46 / 8.17 s | 0.803 |

Per-clip outputs: `benchmarks/results/s23/asr/asr_<model>_<lang>.jsonl`; summary `summary.jsonl`; peak RSS `stats.txt`.

## Caveats
- Gemma models are general multimodal LLMs, not dedicated ASR models; this compares what a user can run in Gallery's
  Audio Scribe today, not the best possible Gemma ASR setup (e.g. prompt tuning). Gemma's sampler is its shipped
  default, not greedy; a second Gemma run could differ slightly.
- One reference is truncated (en clip 1672): every model produced the same extra sentence; it costs all systems equally.
- 100 clips per language: differences of ~1 point are within noise; the gaps here (3-6x zh, ~28% en) are not.
- FLEURS is single-speaker read speech: it measures transcription only. MOSS-TD's diarization (its main purpose) is not
  exercised here; it is scored separately against human labels on AISHELL-4 and AMI meetings (`docs/diarization_results.md`).
