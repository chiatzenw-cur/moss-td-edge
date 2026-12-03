# MOSS-TD Edge

**Who said what, transcribed on a phone with no network.**

MOSS-TD Edge runs [MOSS-Transcribe-Diarize](https://huggingface.co/OpenMOSS-Team/MOSS-Transcribe-Diarize) (OpenMOSS, 0.9B,
Apache-2.0) fully offline on a Samsung Galaxy S23+, on the CPU. One pass gives the transcript, a speaker label for every
line, and timestamps: `[start][S01]text[end]`.

It ships two ways:

- **A C++ engine** (LiteRT CompiledModel, XNNPACK) with the full feature set: native audio front end, lossless
  speculative decoding, and whole-meeting windowing with speaker linking across windows.
- **A standard `.litertlm` file** that runs in Google's stock LiteRT-LM runtime and the unmodified
  [AI Edge Gallery](https://github.com/google-ai-edge/gallery) app, with no custom code (clips up to 30 s).

<p align="center">
  <img src="docs/media/moss_v2_gallery_meeting_en.jpg" width="340" alt="MOSS-TD Edge v2 in the AI Edge Gallery app: a 3-speaker English meeting clip transcribed with speaker labels and timestamps">
</p>
<p align="center"><sub>The stock AI Edge Gallery app on the S23+, CPU only. A 29.5 s clip from the AMI meeting corpus (IS1009a, 0:57-1:27):
three people agree to introduce themselves, then give their names and roles. Three speakers separated, 1.59 GB of RAM,
first token in 8.1 s. <a href="docs/media/moss_v2_gallery_meeting_en.mp4">Screen recording (30 s)</a>.</sub></p>

**Technical report (PDF):** [MOSS-TD-Edge_report.pdf](docs/report/MOSS-TD-Edge_report.pdf). It covers the
optimization log, accuracy, negative results and the full metrics ledger.

## Results

All on one Samsung Galaxy S23+ (Snapdragon 8 Gen 2), CPU only, offline. Every number has a command and a raw log; the
before/after for each change is in [benchmarks/results/ledger.md](benchmarks/results/ledger.md).

### Against the audio models Google ships in its own app

Same phone, same stock LiteRT-LM runtime, 100 FLEURS clips per language, the same text normalizer. MOSS-TD also writes
speakers and timestamps; the Gemma models only transcribe.

<p>
  <img src="docs/media/head_to_head_zh.svg" width="420" alt="Mandarin CER: MOSS-TD Edge 4.9%, Gemma-4-E4B 15.0%, Gemma-3n-E2B 31.4%">
  <img src="docs/media/head_to_head_en.svg" width="420" alt="English WER: MOSS-TD Edge 7.2%, Gemma-4-E4B 10.0%, Gemma-3n-E2B 10.1%">
</p>

| system | Mandarin CER | English WER | peak RAM | download |
| --- | --- | --- | --- | --- |
| **MOSS-TD Edge v2** | **4.9%** | **7.2%** | **1.46 GB** | **1.1 GB** |
| Gemma-4-E4B-it | 15.0% | 10.0% | 2.8-2.9 GB | 3.7 GB |
| Gemma-3n-E2B-it | 31.4% | 10.1% | 2.9 GB | 3.7 GB |

Inside the Gallery app on the 26 s meeting clip above, MOSS-TD v2 used 1.69 GB. Gemma-4-E4B used 4.06 GB, and Android
closed the app for low memory, twice. Details and caveats (Gemma ran its default sampler; in Gallery it ran on the GPU,
its default): [docs/asr_head_to_head.md](docs/asr_head_to_head.md),
[gallery/README.md](benchmarks/results/s23/litertlm/gallery/README.md).

### Whole meetings, scored against human labels

Eight public meetings, 4 hours of audio, one settings file for all. Each meeting is one run on the phone: pause-cut windows
of about 80 s, then speakers linked across windows with a voice embedding.

<p align="center"><img src="docs/media/speaker_lanes.svg" width="780" alt="Speaker timeline, human labels vs phone output"></p>
<p align="center"><sub>AISHELL-4 S_R004S01C01, 5:30-8:30, single far-field mic. Blue: human annotation. Red: the phone's
output on the same speaker's lane. Whole meeting: DER 5.5%, all 5 speakers found in 39 minutes.</sub></p>

| set | audio | DER | speaker-attributed error | error ignoring speakers | speed |
| --- | --- | --- | --- | --- | --- |
| AISHELL-4, Mandarin, far-field, 1 mic | 4 meetings, 154 min | **10.7%** (best meeting 5.5%) | cpCER 26.3% | CER 14.3% | 0.59-0.80x real time |
| AMI, English, headset mix | 4 meetings, 92 min | 22.8% | cpWER 22.2% | WER 21.2% | 0.54-0.84x real time |

DER from pyannote.metrics (±0.25 s collar, overlapped speech scored). English error is mostly missed overlapped speech: the
model writes one speaker at a time. Per-meeting tables: [docs/diarization_results.md](docs/diarization_results.md).

### How it got fast enough

Each change was profiled before it was made and measured after, on the phone.

| change | metric | before → after |
| --- | --- | --- |
| Speculative decoding (DFlash2 drafter ported from GPU servers), lossless | decode speed | 8.8 → **18.6 tok/s**, token-identical |
| Drafter attention rebuilt (head-major cache, GQA folding) | one draft call | 680 → **23.6 ms** |
| File-backed XNNPACK weight cache | peak memory | 2.6-2.9 → **1.37 GB** |
| Native C++ front end + speculation | 90 s, 3 speakers, end to end | RTF 0.67 → **0.38** |
| `.litertlm`: keep the FFT/mel front end in float, then dynamic int8 | audio encoder per 30 s window | 10.9 → **4.0 s** |
| `.litertlm` end to end, stock runtime | 30 s Mandarin clip | 22.2 → **9.1 s** |
| Resume a window at its last closed timestamp when output hits the 2,048-token context | audio left untranscribed (EN2002a) | 117 s → **0 s** (DER 32.4 → 28.2%) |

What did not work, and the limits, are written up too: a speaker-linking retune that did not ship (perfect linking would
take large-room confusion from 10% to 2.6%, so the embedding is the next lever), and why the GPU and NPU were not used.
See section 4 of the [report](docs/report/MOSS-TD-Edge_report.pdf).

### How the slow parts were found

Each fix started from a measurement on the phone: a stage-by-stage timing of the pipeline, TFLite's op-level profiler
(`benchmark_model --enable_op_profiling`), and peak memory (RSS) per run. Raw profiles and the commands are in
[benchmarks/results/s23/profiles/](benchmarks/results/s23/profiles/README.md).

**1. Decoding was 70% of the time, and each step paid a fixed cost.** A stage timing of the 90 s clip showed the
decoder, not the audio encoder, was the problem. Prefilling 128 tokens cost the same as 5.8 single decode steps, so
pushing more tokens through one pass is almost free. That pointed to speculative decoding: a small draft model proposes
7 tokens and the full model checks all 8 in one pass.

<p align="center"><img src="docs/media/diag_time_budget.svg" width="600" alt="90 s clip: encoder 9.9 s, prefill 7 s, decode 38.9 s"></p>
<p align="center"><img src="docs/media/diag_spec_round.svg" width="520" alt="One speculative round 218 ms vs 506 ms for the same 4.05 tokens greedy"></p>

**2. The first drafter port made decoding slower (77.7 s vs 42 s without it).** The op profile of one draft call
(213 ms) showed half the time in Copy, Transpose and BROADCAST_TO: ops that move memory and do no math. The draft's
attention was repeating the whole 2,048-slot context cache from 8 to 16 heads and concatenating it, in every layer, on
every call. Rewriting the attention around a head-major cache, with the two query heads that share a KV head folded
into rows, cut the call to 23.6 ms. Transpose went from 38.7 ms to 0.06 ms.

<p align="center"><img src="docs/media/diag_draft_ops.svg" width="560" alt="Draft op profile before and after: Copy 50.8 to 4.5 ms, Transpose 38.7 to 0.06 ms"></p>

**3. Memory, not compute, was the wall.** With normal apps open the S23+ has about 2.3-2.7 GB free. The engine peaked
at 2.6 GB, so Android swapped to compressed RAM (load average 25-36, apps killed, USB dropping) and one run took
272.8 s. The weights were being repacked into anonymous memory at load. Pointing XNNPACK's packed-weight cache at a
file (memory-mapped) brought the peak to 1.37 GB at the same speed.

<p align="center"><img src="docs/media/diag_memory.svg" width="600" alt="Peak memory 2.59 GB vs 1.36 GB with the weight cache, against 2.3-2.7 GB free"></p>

**4. In Google's runtime, the int8 encoder was running as float.** The `.litertlm` encoder took 10.9 s per 30 s
window. The op profile showed 66% of the time in `Fully Connected (NC, F32) GEMM`: the weight-only int8 weights were
unpacked to float32 at load (2.94 GB). It also found 26 EXP and 26 SIGN ops (from the erf GELU) on TFLite's slow
reference kernels, splitting the graph into 61 pieces. Rebuilding GELU fixed the split but saved only about 1 s. The
real fix was the int8 GEMM path, which had been rejected because it hurt accuracy. The cause turned out to be the
converter folding `n * 0.0`, which had quantized the FFT and mel front end to int8. With the front end kept in float,
accuracy matched and the encoder dropped to 4.0 s (and 0.81 GB at load).

<p align="center"><img src="docs/media/diag_encoder_ops.svg" width="640" alt="Encoder op profile: v1 12.2 s mostly float32 GEMM, v2 4.6 s with int8 GEMM"></p>

**5. The benchmark found a silent failure.** On fast back-and-forth speech a window's output hit the 2,048-token
context and the rest of the window was dropped without an error (117 s of EN2002a untranscribed). The engine now
resumes the window from its last closed timestamp.

## How it works

```
WAV 16 kHz ─► window cutter (pause cuts, ~80-90 s) ─► native front end (log-mel + prompt ids)
          ─► audio encoder (q8) ─► decoder prefill (KV cache 2,048 slots)
          ─► lossless speculative decoding: DFlash2 draft proposes 7 tokens, verify_8 checks them in one pass
          ─► parser (+ resume at the last closed timestamp if the window ran out of context)
          ─► speaker units (window, local speaker) ─► WeSpeaker ResNet34 embeddings
          ─► constrained agglomerative clustering ─► transcript with global speakers S01..Sn
```

## Repository layout

```
runtime/      C++ engine (runtime/engine/moss_td_engine.cc) and native front end (runtime/frontend/)
conversion/   graph export, .litertlm builder (conversion/litertlm/), speculative-decoding export (conversion/spec/)
benchmarks/   phone scripts, evaluation (benchmarks/eval/), raw results and logs (benchmarks/results/)
scripts/      model download and environment setup
demo/         results page source (demo/results_page/)
docs/         design notes, results write-ups, report/, media/, upstreams.md (pinned sources)
```

Model weights, datasets and upstream clones are not committed; the scripts download them.

## Reproduce

Host setup (Windows + WSL2 Ubuntu 24.04; any Linux works the same):

```bash
bash scripts/setup_wsl_env.sh          # one-time
bash scripts/download_models.sh        # pinned LiteRT weights (INT8 encoder/embedder + INT4 decoder)
bash scripts/run_host_baseline.sh <clip.wav> <tag>
```

On the phone (Android NDK build, then adb):

```bash
bash runtime/engine/build_android.sh                          # builds moss_td_engine for arm64
python conversion/spec/export_spec.py ...                      # speculative-decoding graphs (see docs/spec_decode_results.md)
python conversion/litertlm/build_litertlm.py --build           # the Gallery-compatible .litertlm
```

Evaluation:

```bash
python benchmarks/eval/fleurs_prep.py ...                      # FLEURS subsets
sh benchmarks/phone_asr_matrix.sh                              # head-to-head on the phone
python benchmarks/eval/diar_prep.py aishell4 S_R004S01C01      # meeting + human reference
python benchmarks/eval/score_diar.py --set aishell4 --meeting S_R004S01C01 hyp.txt
```

Phone runs should be detached with `setsid nohup` and the phone kept plugged in; details in
[docs/diarization_results.md](docs/diarization_results.md).

## License and attribution

Apache-2.0 (see [LICENSE](LICENSE)).

- Model: MOSS-Transcribe-Diarize, © OpenMOSS (Apache-2.0).
- LiteRT conversion and the original C++ engine: the `vieenrose/LiteRT` moss-td-port (Apache-2.0). Modified files name
  their origin in the header.
- Speculative-decoding drafter: DFlash2 by wilsonzheng0327, served in sglang-omni (architecture from vllm-project
  speculators).
- Runtime: Google LiteRT and LiteRT-LM (Apache-2.0). Speaker embedding: WeSpeaker ResNet34.
- Evaluation data is downloaded by the scripts, not redistributed: FLEURS (CC BY 4.0), AMI Meeting Corpus (CC BY 4.0),
  AISHELL-4 (CC BY-SA 4.0). Two short cuts are included as test evidence in
  `benchmarks/results/s23/litertlm/gallery/`: 26 s of AISHELL-4 (CC BY-SA 4.0) and 29.5 s of AMI IS1009a (CC BY 4.0).
- Gemma models were used only as benchmark comparisons.
