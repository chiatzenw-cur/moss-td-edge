# MOSS-TD Edge

Fully offline multi-speaker transcription (ASR + diarization + timestamps) on Android,
built on [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)
(0.9B, Apache-2.0) and LiteRT. Output format: `[start][S01]text[end]...`.

> Status: **Fully on-device on a Galaxy S23+:** WAV -> native front end -> speculative decoding (DFlash2) -> speaker-labelled transcript, with 90 s windowing + cross-window speaker linking for long meetings. 90 s clip RTF 0.38; 16-17 min meetings RTF 0.66-0.77 (throttled), speaker attribution 0.96-1.00 vs the full-context model. See [docs/long_audio_results.md](docs/long_audio_results.md), [docs/spec_decode_results.md](docs/spec_decode_results.md).

## Layout

```
runtime/      native pipeline (audio front end, encoder, decoder, kv_cache, speaker_tracker)
android/      app + JNI
conversion/   export / quantize / verify
benchmarks/   run_bench, evaluate, results/
scripts/      download_models.sh, setup_wsl_env.sh, run_host_baseline.sh
docs/         upstreams.md (pinned sources + what already exists)
third_party/  upstream clones (git-ignored)
models/       weights (git-ignored, see scripts/download_models.sh)
```

## Phase 0 quickstart (Windows + WSL2 Ubuntu 24.04)

```bash
# in WSL, from /mnt/e/MOSS-TD-EDGE
bash scripts/setup_wsl_env.sh          # one-time, needs sudo for python3-venv
bash scripts/download_models.sh        # INT8 encoder/embedder + INT4 decoder, ~700 MB, pinned revision
S=third_party/litert-moss/litert/samples/asr/moss_td/space/examples
bash scripts/run_host_baseline.sh $S/jfk.wav jfk
bash scripts/run_host_baseline.sh $S/golden_zh_5min.wav zh5min
```

## Benchmarks

| Metric | Reference | Edge baseline | Optimized |
| --- | --- | --- | --- |
| WER / CER | TBD | TBD | TBD |
| DER | TBD | TBD | TBD |
| Speaker-attributed WER | TBD | TBD | TBD |
| RTF | TBD | TBD | TBD |
| Time to first segment | TBD | TBD | TBD |
| Peak RSS | TBD | TBD | TBD |
| Model size | TBD | ~700 MB (q8 enc/emb + int4 dec) | TBD |
| 30-min thermal stability | — | TBD | TBD |

## License & attribution

Apache-2.0. Model weights © OpenMOSS (Apache-2.0); LiteRT conversion by the
`vieenrose/LiteRT` moss-td-port (Apache-2.0). Modifications are documented per file.
