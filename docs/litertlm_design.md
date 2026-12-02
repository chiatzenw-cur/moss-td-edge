# MOSS-TD as a `.litertlm` (stock LiteRT-LM / Google AI Edge Gallery) — design (2026-12-02)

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
