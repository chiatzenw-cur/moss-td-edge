# Upstreams (pinned 2026-12-01)

| What | Source | Pin | Local path |
| --- | --- | --- | --- |
| Reference impl | github.com/OpenMOSS/MOSS-Transcribe-Diarize | `79c675f` | third_party/MOSS-Transcribe-Diarize |
| LiteRT port + host runner + C++ engine | github.com/vieenrose/LiteRT @ `moss-td-port` | `ac002ab` | third_party/litert-moss (sample: litert/samples/asr/moss_td) |
| LLM runtime study | github.com/google-ai-edge/LiteRT-LM | `49cc335` | third_party/LiteRT-LM |
| Integration target | github.com/google-ai-edge/gallery | `17b3cfc` | third_party/gallery |
| LiteRT weights | hf: Luigi/moss-transcribe-diarize-litert | `d900e517` | models/litert (scripts/download_models.sh) |
| Original weights | hf: OpenMOSS-Team/MOSS-Transcribe-Diarize | latest | models/reference (`download_models.sh reference`) |

Re-clone:

```bash
cd third_party
git clone https://github.com/OpenMOSS/MOSS-Transcribe-Diarize.git
git clone -b moss-td-port --single-branch https://github.com/vieenrose/LiteRT.git litert-moss
git clone https://github.com/google-ai-edge/LiteRT-LM.git
git clone https://github.com/google-ai-edge/gallery.git
```

## What the port already gives us (read before writing code)

From `litert-moss/litert/samples/asr/moss_td/README.md`:

- 3 flatbuffers: encoder `(1,80,3000)->(1,375,1024)`; embedder (`embed_1`, `embed_128`, `logits`);
  decoder (`prefill_128`, `prefill_1024`, `decode`) with **external KV** `28 x 2 x (1,N,8,128)`.
- f32 pipeline is **byte-identical** to official PyTorch on jfk / 5 min en / 5 min zh.
  q8 and int4-b32 differ only in near-tie timestamp digits (text-only 100% on jfk).
- `engine_cpp/moss_td_engine.cc`: C++ CompiledModel engine with KV TensorBuffers aliased as
  input+output -> **1.51 GB peak RSS** (int4 dec, ekv1792) on x86. Front end (mel, tokenizer)
  still precomputed in Python (`prep_engine_inputs.py`).
- Exynos 1280 phone (CPU, q8, benchmark_model composed): jfk RTF ~6.8, zh90s RTF ~4.1, decode ~1.15 tok/s.
  fp16 decoder on CPU OOM-rebooted an 8 GB phone.
- Prompt uses time markers every **5 s** (`processor_config.json`), not 2 s.

### Implication for our plan

The host runner + C++ engine exist. Our real Phase 1 work is:
1. Native front end (log-mel + Qwen tokenizer + transcript parser) so the engine runs without Python.
2. Cross-compile engine for arm64, run on S23 (Snapdragon 8 Gen 2, has dotprod/i8mm — should beat the Exynos numbers a lot).
3. GPU backend for encoder/prefill; KV dtype; long-audio windowing + cross-window speaker tracking.
