# Fully on-device pipeline (S23+, 2026-12-02)

WAV -> native C++ front end (`runtime/frontend/frontend.h`: WAV reader, Whisper log-mel, prompt builder,
byte-level detokenizer, `[t][Sxx]text[t]` parser) -> encoder -> prefill -> DFlash2 speculative decode -> segments.
No host step. `benchmarks/phone_e2e.sh`, q8, 4 threads, `--weight-cache`. Transcripts: `benchmarks/results/s23/*_e2e.txt`.

| clip | front end | total | RTF | speakers / segments | peak RSS |
| --- | --- | --- | --- | --- | --- |
| jfk 11 s (en) | 0.14 s | 7.4 s | 0.67 | 1 / 3 | 1.39 GB |
| zh 90 s, 3 speakers, greedy | 0.65 s | 60.4 s | 0.67 | 3 / 7 | 1.36 GB |
| zh 90 s, 3 speakers, **speculative** | 0.68 s | **34.4 s** | **0.38** | 3 / 7 | 1.71 GB |

- Spec vs greedy on the native path: **tokens identical** (lossless holds end to end). 1.76x end-to-end.
- Native front end vs Python reference: prompt ids and chunk lengths identical; mel max |diff| 1.2e-5 (mean 8e-8).
  That is enough to flip a few near-tie decisions of the int8 model vs the Python-prepped run (two timestamp digits,
  原依 -> 援依; the shipped reference transcript has 援依). Numerical sensitivity, not a front-end error.
- jfk RTF is bounded by the encoder: it always processes a full 30 s chunk (3.4 s) for 11 s of audio.

---

# Speculative decoding (DFlash2) — on-device results (S23+, 2026-12-02)

Engine: `runtime/engine/moss_td_engine.cc --draft --selector --weight-cache`, 4 threads, CPU/XNNPACK.
Graphs: `conversion/spec/export_spec.py` (decoder with `aux` + `verify_8`, embedder with `logits_8`,
DFlash2 draft with head-major context cache), selector codebooks fp16 (mmap). Settle gate before every run
(SoC < 45 C, load1 < 3). Log: `benchmarks/results/s23/spec_matrix_zh90s.log`.

**90 s, 3-speaker Mandarin clip:**

| decoder | greedy decode | speculative decode | speed-up | end-to-end (enc+prefill+decode) | RTF | peak RSS (greedy -> spec) | tokens identical |
| --- | --- | --- | --- | --- | --- | --- | --- |
| q8 | 41.95 s, 8.80 tok/s | **19.83 s, 18.61 tok/s** | **2.12x** | 60.0 s -> **40.9 s** | 0.67 -> **0.45** | 1365 -> 1713 MB | yes |
| int4-b32 | 40.40 s, 8.71 tok/s | **18.10 s, 19.44 tok/s** | **2.23x** | 65.2 s -> **37.8 s** | 0.72 -> **0.42** | 1175 -> **1518 MB** | yes |

**jfk 11 s, English, 1 speaker** (`benchmarks/results/s23/spec_matrix_jfk.log`):

| decoder | greedy decode | speculative decode | speed-up | end-to-end | tokens/round | tokens identical |
| --- | --- | --- | --- | --- | --- | --- |
| q8 | 7.64 s, 9.29 tok/s | **2.18 s, 32.50 tok/s** | **3.5x** | 12.9 s -> 6.7 s | 5.92 | yes |
| int4-b32 | 7.19 s, 9.88 tok/s | **2.37 s, 29.93 tok/s** | **3.0x** | 12.2 s -> 7.3 s | 5.46 | yes |

Per round (q8, 91 rounds, 4.05 tokens/round): verify_8 152 ms · draft 25 ms · logits_8 x2 34 ms · selector 7 ms.
The verify pass is now the cost floor (~1.35x one greedy step for 8 tokens).

## How we got there (on device)
| step | draft `propose` | spec decode, 90 s clip | note |
| --- | --- | --- | --- |
| first export | 680 ms/call in engine (213 ms isolated) | 77.7 s (slower than greedy) | attention materialized the whole context cache: repeat_interleave 8->16 heads + concat + transposes, every layer |
| head-major cache + GQA folding | **23.6 ms/call** (9x) | **19.8 s** | transposes 39 -> 0.06 ms, broadcasts 18 -> 0.003 ms, copies 51 -> 4.5 ms (op profile) |

Memory: without the XNNPACK weight cache the q8 run peaked at 2.6-2.9 GB, above the ~2.4 GB the phone had free,
and thrashed (spec decode 272.8 s). With the weight cache: 1.37 GB greedy / 1.71 GB spec, same speed.

---

# Host prototype results (2026-12-01)

Prototype: `conversion/spec/dflash_proto.py` — official MOSS-TD (f32 PyTorch, trust_remote_code) as target,
DFlash drafts re-implemented from `vllm-project/speculators@9a74c67` (`models/dflash`, `models/dflash2`).
Inputs: the same mel/prompt ids the phone engine uses (`data/engine_inputs/*`). Greedy, block 8 (7 proposals).
Raw JSON: `benchmarks/results/spec/`.

| clip | draft | identical to greedy | target passes (greedy -> spec) | tokens / round | mean accepted | zero-accept rounds |
| --- | --- | --- | --- | --- | --- | --- |
| jfk 11 s (en, 1 spk) | DFlash v1 (48k vocab) | **yes** | 70 -> 11 | **6.36** | 5.45 | 0 / 11 |
| jfk 11 s | DFlash2 (full vocab + selector) | **yes** | 70 -> 12 | 5.83 | 4.92 | 0 / 12 |
| zh 90 s (Legislative Yuan, 3 spk) | DFlash v1 | **yes** | 368 -> 95 | 3.87 | 2.88 | 18 / 95 |
| zh 90 s | DFlash2 | **yes** | 368 -> 89 | **4.13** | 3.15 | 20 / 89 |

Lossless in every run (byte-identical token sequences), which also validates the re-implementation.
Host wall-clock is not meaningful here (PyTorch CPU, draft context recomputed every round); the phone metric is
target passes, since each pass is ~one fixed-cost decode step (see decision log D7).

## Why Mandarin acceptance is lower than the model card (zh ~5.5-6.1)
- **DFlash v1 vocabulary:** 17 / 368 tokens (4.6%) of this transcript are outside the 48k draft vocab and can never be
  proposed — and they are common legislative words that Qwen BPE merges into single tokens
  (会议室, 召开, 宪法, 议事, 院院长, 完毕 ...). jfk: 0%. DFlash2's full vocabulary removes this.
- **DFlash2 first-mismatch analysis (76 rejections):** timestamps 10, speaker tags 0, text 66. Text misses are mostly
  (a) BPE granularity — right characters, different segmentation (院 vs 院院长, 第 vs 第六, 部 vs 相关), and
  (b) homophones / proper names (郑->曾, 民->明, 中->忠 in the name 曾明忠; 离->厘).
- The card's zh numbers are on conversational YODAS2; this clip is formal and name-dense. Domain matters.

## Expected phone impact (estimate, to be measured)
Per round on S23 ~ one 8-token verify (~1 decode step, ~125-150 ms) + draft (5 layers on 8 tokens, + full-vocab head
for DFlash2). At ~190 ms/round: zh-legislative 4.1 tok/round -> ~22 tok/s (2.2x); English 5.8-6.4 -> ~30+ tok/s (3x).

## Next
1. Export decoder with aux hidden outputs (layers 2/14/25 inputs) + `verify_8` signature.
2. Export the draft (DFlash2 backbone; reuse the embedder `logits` path for the full-vocab unary head; selector in C++).
3. C++ speculation loop; measure tokens/round with the q8/int4 target and real S23 latency.
