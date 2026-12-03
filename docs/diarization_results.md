# Who said what: speaker-attributed transcription of real meetings, on the phone

MOSS-TD Edge transcribes whole meetings on a Samsung S23+ (CPU, 4 threads, fully offline) and labels every line with
a speaker and timestamps. This page scores that output against **human labels** on public meeting corpora.

Status: AMI (English) done; AISHELL-4 (Mandarin) running on the phone. Numbers will be added below when it finishes.

## Setup

- **System**: the C++ engine (`moss_td_engine`): native front end, q8 encoder/decoder, lossless speculative decoding
  (DFlash2), ~80 s windows, speaker linking across windows with a WeSpeaker embedding (`benchmarks/phone_diar.sh`).
  Each meeting is one run over the full recording. The phone is cooled to < 42 °C before each meeting.
- **AMI** (CC BY 4.0), 4 meetings: IS1009a, ES2004a, TS3003a, EN2002a. Audio is the Mix-Headset recording (mix of
  the close-talk mics). Reference segments + scoring region come from the standard `only_words` setup of
  `pyannote/AMI-diarization-setup`. Reference words come from the AMI manual annotations 1.6.2.
- **AISHELL-4** (CC BY-SA 4.0), 4 test meetings, one per room size (S/M/L): far-field array, channel 0 only.
  The reference keeps fillers (呃, 嗯), which the model often omits, so CER is pessimistic.
- **Metrics** (`benchmarks/eval/score_diar.py`):
  - **DER**: pyannote.metrics, ±0.25 s collar, overlap scored, inside the UEM. Split into missed speech, false alarm
    and speaker confusion.
  - **cpWER / cpCER**: each speaker's words joined in time order. Hypothesis speakers are matched to reference
    speakers to minimize total edits (Hungarian; unmatched speakers count against empty text). The rate is
    errors / reference words.
  - **WER ignoring speakers**: all hypothesis text vs all reference text, each in time order.
  - Text normalization is the same as the FLEURS head-to-head (Whisper EN normalizer; zh: t2s, numerals,
    punctuation).

## AMI results (English, 92 min, 4 speakers per meeting)

| meeting | min | speakers ref / found | DER | missed | false alarm | confusion | cpWER | WER ignoring speakers | RTF | peak RAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| IS1009a | 14.0 | 4 / 5 | 14.8% | 12.0% | 1.0% | 1.7% | 21.4% | 18.3% | 0.54 | 2.15 GB |
| ES2004a | 17.5 | 4 / 6 | 15.2% | 14.3% | 0.5% | 0.4% | 12.8% | 15.3% | 0.66 | 2.07 GB |
| TS3003a | 25.1 | 4 / 5 | 22.7% | 18.4% | 1.1% | 3.2% | 21.9% | 12.5% | 0.61 | 2.04 GB |
| EN2002a | 35.7 | 4 / 4 | 32.4% | 31.2% | 0.2% | 1.0% | 29.5% | 30.6% | 0.81 | 2.13 GB |
| **pooled** | 92.3 | | **24.8%** | | | | **24.2%** | 23.2% | 0.54-0.81 | ~2.1 GB |

Pooled DER is accumulated over all four meetings. Pooled cpWER and WER are weighted by reference words.

How to read it:
- **Speaker tracking is the strong part.** Speaker confusion is 0.4-3.2%. Across ~90 min of meetings, split into
  ~80 s windows, the linking stage keeps the same person under the same label. Extra "speakers" (5-6 found vs 4)
  hold very little speech.
- **Who-said-what costs little.** cpWER is within ~1-3 points of plain WER on three meetings. TS3003a is the
  exception: a few long turns went to the wrong label (+9 points). ES2004a shows cpWER *below* plain WER. That
  happens on overlapped speech, where one flat time-ordered stream lines up worse than per-speaker streams, so the
  "ignoring speakers" figure is not a strict lower bound.
- **Missed speech is nearly all of the DER.** The breakdown is in `benchmarks/eval/diar_analyze.py` and
  `benchmarks/results/s23/diar/ami_analysis.txt`. There are three causes:
  1. **Tight segment edges.** Most uncovered speech comes in many short pieces (TS3003a: 267 pieces, only 3 s of it
     in gaps ≥ 3 s). The model's segment boundaries are tighter than the human ones, even after the 0.25 s collar.
     No words are lost: TS3003a has the best plain WER (12.5%).
  2. **Overlapped speech.** The model writes one speaker at a time. When two people talk at once, the second counts
     as missed. EN2002a is 27% overlapped speech.
  3. **Windows that stop early.** In 7 of EN2002a's 26 windows (1 in ES2004a), the model ended its output
     mid-segment. The rest of that window, 117 s or 5.5% of the meeting, was never transcribed. This is fixable in
     the engine: when a window ends on an unclosed segment, re-decode from the last closed timestamp.
- **Speed and memory**: 0.54-0.81× real time (a 36-minute meeting takes 29 minutes), ~2.1 GB peak, all on CPU.
  The longer meetings are slower because the phone heats up and throttles.

## AISHELL-4 results (Mandarin)

Running: S_R003S01C01, S_R004S01C01, M_R003S01C01, L_R003S01C02 (37-39 min each, 5-6 speakers).

## Reproduce

```
python benchmarks/eval/diar_prep.py ami IS1009a ES2004a TS3003a EN2002a      # needs data/ami/* (see docstring)
python benchmarks/eval/diar_prep.py aishell4 S_R003S01C01 S_R004S01C01 M_R003S01C01 L_R003S01C02
adb push data/diar/<set>/<m>/audio.wav /data/local/tmp/moss/diar/<set>_<m>.wav
adb shell "cd /data/local/tmp/moss && setsid nohup sh phone_diar.sh <set>_<m> ... > diar.out 2>&1 < /dev/null &"
python benchmarks/eval/score_diar.py --set ami --meeting IS1009a benchmarks/results/s23/diar/ami_IS1009a.txt
python benchmarks/eval/diar_analyze.py --set ami IS1009a ES2004a TS3003a EN2002a
```

Run it detached with `setsid`. A plain `nohup` run was killed when the USB cable was unplugged.
