# MOSS-TD as a `.litertlm` (stock LiteRT-LM / Google AI Edge Gallery) — design + results (2026-12-02)

## Result: it runs in the stock runtime
`MOSS-TD-Edge_q8.litertlm` (944.5 MB: encoder weight-only int8 + in-graph float mel front end, embedder and
decoder dynamic int8, tied embedding deduplicated by the builder) runs with **no MOSS-TD code in the runtime**:

| where | clip | time | RTF | peak RSS | output |
| --- | --- | --- | --- | --- | --- |
| host, `litert-lm` Python (CPU) | jfk 11 s | 16.5 s | — | — | correct text, timestamps, [S01] |
| host | zh 30 s | 16.8 s | — | — | correct structure, minor char diffs |
| **S23+, LiteRT-LM Android C API (CPU, 4 thr)** | jfk 11 s | 19.0 s | 1.73 | 2.08 GB | identical to host |
| **S23+** | zh 30 s | 22.2 s | 0.74 | 2.17 GB | 2 char slips (处里/帅同 vs 处理/率同) |

Transcripts: `benchmarks/results/s23/litertlm/`. Build: `conversion/litertlm/` (`export_litertlm_graphs.py`,
`build_litertlm.py`), checks: `--component check` (marker layout for all 375 lengths + graph vs reference),
`verify_encoder_tflite.py` (exported graph vs reference).

**Gallery build** (`build_litertlm.py --build`, default since 2026-12-03): `MOSS-TD-Edge_q8_gallery.litertlm`, 1100.1 MB,
weights kept inside each model section. The deduplicated 944 MB file (`--dedupe`) stores the tied embedding in a shared
`TFLiteWeights` section, which needs LiteRT-LM runtime >= 0.19.0; Gallery 1.0.23 (runtime 0.18.1) fails with
`Failed to open tflite_weights:tf_lite_embedder`. The 1100 MB file gives the same jfk transcript on the S23 (C API, RTF 1.39).

**Runs in stock Google AI Edge Gallery 1.0.23 (Play Store), Audio Scribe task, 2026-12-03:** local import (audio on,
TopK 1, temperature 0, max tokens 1024), 4.6 s recorded clip -> `[0.48][S01]哈基米哈基米哈基米哈基米哈基米[4.22]`.
Gallery stats: TTFT 13.8 s, prefill 94.9 tok/s, decode 25.4 tok/s, 143 in / 32 out, RAM 3.25 GB. TTFT is dominated by
the encoder always processing the full 30 s window (fixed cost) — the obvious next win (GPU encoder / shorter windows).
Screenshot: `benchmarks/results/s23/litertlm/gallery_audio_scribe.png`.

**v2 in stock Gallery (same import settings), 2026-12-03:** 26.3 s cut of a 5-speaker AISHELL-4 meeting: init 2.9 s,
TTFT 8.1 s (v1: 13.8 s), prefill 165.5 tok/s, decode 21.5 tok/s, 414 in / 173 out, **RAM 1.69 GB** (v1: 3.25 GB), all 5
speakers separated, same text as the C++ engine. Gemma-4-E4B-it in the same task on the same clip used 4.06 GB, and
Android killed Gallery with `LOW_MEMORY` twice (phone in normal use). Details, recordings and caveats:
`benchmarks/results/s23/litertlm/gallery/README.md`.

### v2: 2.4x faster end to end (2026-12-03), `MOSS-TD-Edge_v2.litertlm` (1100.5 MB)
Op profile of v1's encoder: 10.9 s per call, mostly F32 GEMM (weight-only int8 is dequantized to float by XNNPACK)
plus 26 EXP ops (from the erf polynomial) left on the slow reference path. Two fixes:
1. **GELU rebuilt from delegable ops** (`gelu_exact_delegable`: no EXP/SIGN; exp(-y) = 1/sigmoid(y) - 1), still exact
   to 4.6e-7. XNNPACK partitions 61 -> 9.
2. **The "runtime zero" was being folded** (`n * 0.0`), so the DFT kernel + mel filterbank were int8 constants: that,
   not the transformer, is why dynamic int8 lost accuracy. `relu(-n)` cannot be folded -> front end stays float and the
   dynamic-int8 encoder reaches cosine 0.998-0.999 (same as the engine's q8 encoder), 3.9-4.1 s per call (was 10.9 s).

S23, C API, CPU 4 thr: jfk 8.0 s (RTF 0.73, was 1.73), zh 30 s 9.1 s (RTF 0.30, was 0.74), identical transcripts,
peak RSS 1.57 GB (was 2.08). GPU backend: LiteRT-LM runs only `prefill_decode` on GPU; the audio encoder stays on CPU,
so encoder speed on CPU is what sets time to first token. All numbers: `benchmarks/results/ledger.md`.

### Issues found and fixed while building
1. **Pending time marker** — markers appear only once the duration reaches them; for n_tok in (62k, 62.5k) the
   remaining audio takes the marker's slots. Caught by the exhaustive layout check (n_tok = 187 failed first).
2. **erf GELU** — litert-torch 0.9.1 lowers exact GELU via its JAX bridge, which fails to serialize; replaced by an
   erf-free exact GELU (Abramowitz-Stegun 7.1.26, |err| < 1.5e-7). Graph still matches the original to ~1e-4.
3. **Hybrid BATCH_MATMUL** — an int8 constant on the left operand fails to prepare in TFLite; filterbank moved right.
4. **Dynamic int8 hurt this encoder** — mean feature cosine 0.95-0.97 (min 0.40) vs 0.998 for the port's q8
   encoder; f32 graph exact (1.0000). Weight-only int8 (int8 weights, float activations): **0.9994-0.9998**, same size.

Goal: a single `.litertlm` that the **stock** LiteRT-LM runtime (and so Gallery's audio task, via local import or a
future allowlist entry) runs with no custom code. Our C++ engine stays the full experience (speculative decoding,
long-meeting windowing, cross-window speaker linking); this file is the "runs in the Google stack" contribution.

## Contract (verified against LiteRT-LM `22c0180` source + the working VibeVoice-ASR-Streaming file)

Template: `litert-community/VibeVoice-ASR-Streaming-1.5B` uses LiteRT-LM's **generic** model type with raw-waveform
audio (`litertlm_peek` dump in `~/ref/vv`).

| piece | requirement | MOSS-TD plan |
| --- | --- | --- |
| metadata | `generic_model { audio_enabled, skip_mel_spectrogram_extraction: true, audio_sample_rate_hz, audio_frame_length = audio_hop_length, audio_token_regex, start_of_audio_token, audio_suffix }` + `jinja_prompt_template` + `stop_tokens` | 16 kHz, frame = hop = **1280 samples (80 ms = 1 audio token)**, placeholder `<\|audio_pad\|>`, `<\|audio_start\|>` / `<\|audio_end\|>`, stop `<\|im_end\|>` |
| `embedder` section | signatures `decode_embedder` (token_ids [1,1]) and `prefill_embedder_N`; in `token_ids` -> out `embeddings` | tied embedding, int8 |
| `prefill_decode` section | `prefill_N` / `decode`; inputs `embeddings`, `input_pos`, `mask`, `kv_cache_{k,v}_i`; **`decode` outputs `logits`** | port's decoder + tied lm_head in-graph; KV head-major like VibeVoice `(1,8,T,128)` |
| `audio_encoder_hw` section | one signature (`encode`); input `audio` [1, frames, frame_len], optional `mask` input (valid frames); output `features` [1, tokens, D], optional `mask_out` (bool/uint8) = valid output tokens | see below |
| shrink factor | runtime computes `input_frames / output_tokens` (integer, must be > 0) and allocates `frames/shrink` tokens per window | **declare 386 input frames** (30.88 s) and 386 output tokens -> shrink 1 |

## Audio encoder graph (all in-graph, no runtime preprocessing)
`audio [1,386,1280]` + `mask [1,386]` ->
1. flatten, take the first 480 000 samples (30 s window, zero-padded by the runtime);
2. **Whisper log-mel in-graph**: reflect pad 200, STFT as `conv1d` with Hann-windowed DFT kernels (402x1x400, stride 160),
   power, Slaney filterbank matmul, log10(max(., 1e-10)), drop last frame, clamp to max-8, (x+4)/4  -> [80, 3000];
3. Whisper-medium encoder -> 4x time merge -> VQAdaptor -> [375, 1024];
4. **time markers in-graph**: static gather from `[audio(375); digit_embeddings(10)]` into the fixed layout of the full
   30 s span (`62 audio, '5', 62 audio, '1','0', ...`) -> `features [1,386,1024]`;
5. `n_tok = #valid frames`; `valid = n_tok + sum_k [n_tok >= 62.5k] * digits(5k)` (k = 1..6); `mask_out = arange(386) < valid`.
   For any clip <= 30 s the valid prefix of the full layout equals `common.audio_span_ids(n_tok)` exactly.

## Limits (stock runtime)
- One window: clips <= 30 s (+0.88 s slack). Longer audio is split by the runtime into windows that each restart the
  markers at "5" — wrong absolute timestamps; would need a chunk-index input the runtime doesn't provide.
- No speculative decoding (runtime MTP path is model-specific), no cross-window speaker linking.
- Prompt: Jinja template always injects MOSS-TD's trained instruction (the model was trained on that exact prompt).

## Validation plan
1. Host: run the new encoder graph vs our C++ front end + port encoder on jfk / zh 30 s: features + valid count identical
   to `prompt.build()` span.
2. Phone: LiteRT-LM C API driver (`benchmarks/competitors/litertlm_audio_bench.c`) on the built `.litertlm`;
   transcript vs our engine on the same <=30 s clips.
3. Gallery: import the local `.litertlm` (audio enabled) into a stock Gallery build/release and record a clip.
