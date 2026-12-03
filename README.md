# MOSS-TD Edge

Fully offline multi-speaker transcription (ASR + diarization + timestamps) on Android,
built on [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize)
(0.9B, Apache-2.0) and LiteRT. Output format: `[start][S01]text[end]...`.

> Status: **Fully on-device on a Galaxy S23+:** WAV -> native front end -> speculative decoding (DFlash2) -> speaker-labelled transcript, with windowing + cross-window speaker linking for long meetings. Also packaged as a stock `.litertlm` that runs in Google AI Edge Gallery. Results below.

**Technical report (PDF):** [docs/report/MOSS-TD-Edge_report.pdf](docs/report/MOSS-TD-Edge_report.pdf): optimization log, accuracy, negative results, full metrics ledger.

<p align="center"><img src="docs/media/moss_v2_gallery_meeting.png" width="360" alt="MOSS-TD Edge v2 in the AI Edge Gallery app: five speakers separated, with timestamps, on a 26 s meeting clip"></p>
<p align="center"><sub>The stock AI Edge Gallery app (Audio Scribe) on the S23+: a 26 s AISHELL-4 meeting cut, five speakers separated, 1.5-1.7 GB RAM.
<a href="docs/media/moss_v2_gallery_meeting.mp4">Screen recording</a>.</sub></p>

## Layout

```
runtime/      C++ engine (runtime/engine/moss_td_engine.cc) and native front end (runtime/frontend/)
conversion/   graph export, .litertlm builder (conversion/litertlm/), speculative-decoding export (conversion/spec/)
benchmarks/   phone scripts, evaluation (benchmarks/eval/), raw results and logs (benchmarks/results/)
scripts/      download_models.sh, setup_wsl_env.sh, run_host_baseline.sh
demo/         results page (demo/results_page/)
docs/         design notes, results write-ups, report/, upstreams.md (pinned sources)
third_party/  upstream clones (git-ignored)
models/       weights (git-ignored, see scripts/download_models.sh)
```

## Host quickstart (Windows + WSL2 Ubuntu 24.04)

```bash
# in WSL, from /mnt/e/MOSS-TD-EDGE
bash scripts/setup_wsl_env.sh          # one-time, needs sudo for python3-venv
bash scripts/download_models.sh        # INT8 encoder/embedder + INT4 decoder, ~700 MB, pinned revision
S=third_party/litert-moss/litert/samples/asr/moss_td/space/examples
bash scripts/run_host_baseline.sh $S/jfk.wav jfk
bash scripts/run_host_baseline.sh $S/golden_zh_5min.wav zh5min
```

## Results (Samsung Galaxy S23+, CPU only, offline)

| what | result | details |
| --- | --- | --- |
| Accuracy vs Google's Gallery audio models (FLEURS, 100 clips/lang, same phone + stock LiteRT-LM) | zh CER **4.9%** vs 15.0% (Gemma-4-E4B) / 31.4% (Gemma-3n-E2B); en WER **7.2%** vs 10.0% / 10.1% | [docs/asr_head_to_head.md](docs/asr_head_to_head.md) |
| Memory / size in the stock runtime | **1.46 GB** peak, 1.1 GB file (Gemma: 2.8-2.9 GB, 3.7 GB) | same |
| Whole meetings vs human labels, Mandarin far-field (AISHELL-4, 4 meetings, 154 min) | DER **10.7%** (best 5.5%), cpCER 26.3% | [docs/diarization_results.md](docs/diarization_results.md) |
| Whole meetings vs human labels, English (AMI, 4 meetings, 92 min) | DER 22.8%, cpWER 22.2% | same |
| Speculative decoding (DFlash2), lossless | decode 8.8 -> **18.6 tok/s**, token-identical | [docs/spec_decode_results.md](docs/spec_decode_results.md) |
| 90 s, 3-speaker clip, end to end | RTF **0.38** (34 s) | same |
| Meetings, end to end | 0.54-0.84x real time, ~2.1 GB peak | [docs/diarization_results.md](docs/diarization_results.md) |
| Runs in the unmodified Google AI Edge Gallery app | yes (`.litertlm`, Audio Scribe): 26 s 5-speaker clip, all speakers separated, first token 8.1 s, **1.69 GB** RAM. Gemma-4-E4B on the same clip: 4.06 GB, app killed by Android for low memory | [gallery/README.md](benchmarks/results/s23/litertlm/gallery/README.md) |

Every number, before and after each change: [benchmarks/results/ledger.md](benchmarks/results/ledger.md).

## License & attribution

Apache-2.0 (see [LICENSE](LICENSE)). Model weights © OpenMOSS (MOSS-Transcribe-Diarize, Apache-2.0); LiteRT conversion
by the `vieenrose/LiteRT` moss-td-port (Apache-2.0); DFlash2 speculative-decoding drafter by wilsonzheng0327
(served in sglang-omni; architecture from vllm-project speculators); runtime: Google LiteRT and LiteRT-LM (Apache-2.0); speaker
embedding: WeSpeaker. Modifications are documented per file.

Evaluation data (downloaded by the scripts, not redistributed): FLEURS (CC BY 4.0), AMI Meeting Corpus (CC BY 4.0),
AISHELL-4 (CC BY-SA 4.0).
