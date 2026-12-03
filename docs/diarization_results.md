# Who said what: speaker-attributed transcription of real meetings, on the phone

MOSS-TD Edge transcribes whole meetings on a Samsung S23+ (CPU, 4 threads, fully offline) and labels every line with
a speaker and timestamps. This page scores that output against **human labels** on public meeting corpora.

**Summary (8 meetings, 4 h of audio, one settings file for all):**

| set | audio | DER | cpWER / cpCER | WER / CER ignoring speakers | speed | RAM |
| --- | --- | --- | --- | --- | --- | --- |
| AMI (English, headset mix) | 92 min | 22.8% | 22.2% | 21.2% | 0.54-0.84× real time | ~2.1 GB |
| AISHELL-4 (Mandarin, far-field) | 154 min | 10.7% | 26.3% | 14.3% | 0.59-0.80× real time | ~2.1 GB |

On English, the DER is mostly missed speech: tight segment edges and overlapped talk. Who-said-what is reliable.
The English numbers include the resume fix below (EN2002a: DER 32.4% -> 28.2%; pooled 24.8% -> 22.8%). On Mandarin, the DER is low, and the error that remains is speaker confusion in the large room.

## Setup

- **System**: the C++ engine (`moss_td_engine`): native front end, q8 encoder/decoder, lossless speculative decoding
  (DFlash2), ~80 s windows, speaker linking across windows with a WeSpeaker embedding (`benchmarks/phone_diar.sh`).
  Each meeting is one run over the full recording. The phone is cooled to < 42 °C before each meeting.
- **AMI** (CC BY 4.0), 4 meetings: IS1009a, ES2004a, TS3003a, EN2002a. Audio is the Mix-Headset recording (mix of
  the close-talk mics). Reference segments + scoring region come from the standard `only_words` setup of
  `pyannote/AMI-diarization-setup`. Reference words come from the AMI manual annotations 1.6.2.
- **AISHELL-4** (CC BY-SA 4.0), 4 test meetings covering all three room sizes (S/M/L): far-field array, channel 0
  only. Reference segments and text come from the TextGrids; tags like `<sil>` are removed. The UEM is the whole
  recording.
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
| EN2002a, before the fix | 35.7 | 4 / 4 | 32.4% | 31.2% | 0.2% | 1.0% | 29.5% | 30.6% | 0.81 | 2.13 GB |
| EN2002a, with resume | 35.7 | 4 / 5 | **28.2%** | 26.8% | 0.4% | 1.0% | **25.8%** | 26.8% | 0.84 | 2.13 GB |
| **pooled** (with resume) | 92.3 | | **22.8%** | | | | **22.2%** | 21.2% | 0.54-0.84 | ~2.1 GB |
| pooled, before the fix | 92.3 | | 24.8% | | | | 24.2% | 23.2% | 0.54-0.81 | ~2.1 GB |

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
  3. **Windows that stop early (fixed).** In 7 of EN2002a's 26 windows (1 in ES2004a) the output stopped
     mid-segment, and 117 s (5.5% of the meeting) was never transcribed. See "Fix: resume at the context limit".
- **Speed and memory**: 0.54-0.84× real time (a 36-minute meeting takes 30 minutes), ~2.1 GB peak, all on CPU.
  The longer meetings are slower because the phone heats up and throttles.

## AISHELL-4 results (Mandarin, far-field, 154 min, 5-6 speakers per meeting)

| meeting (room) | min | speakers ref / found | DER | missed | false alarm | confusion | cpCER | CER ignoring speakers | RTF | peak RAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S_R003S01C01 (small) | 37.0 | 5 / 6 | 9.2% | 1.6% | 1.2% | 6.3% | 25.6% | 12.5% | 0.68 | 2.17 GB |
| S_R004S01C01 (small) | 39.1 | 5 / 5 | 5.5% | 4.0% | 0.1% | 1.4% | 9.9% | 6.9% | 0.59 | 2.14 GB |
| M_R003S01C01 (medium) | 38.0 | 6 / 7 | 7.7% | 3.6% | 0.3% | 3.8% | 22.7% | 16.0% | 0.70 | 2.12 GB |
| L_R003S01C02 (large), before the fix | 39.4 | 6 / 11 | 19.1% | 5.9% | 3.1% | 10.1% | 43.7% | 22.4% | 0.77 | 2.11 GB |
| L_R003S01C02 (large), with resume | 39.4 | 6 / 11 | 20.3% | 5.3% | 3.0% | 12.0% | 46.1% | 21.6% | 0.80 | 2.12 GB |
| **pooled** (with resume) | 153.5 | | **10.7%** | | | | **26.3%** | 14.3% | 0.59-0.80 | ~2.1 GB |
| pooled, before the fix | 153.5 | | 10.4% | | | | 25.7% | 14.5% | 0.59-0.77 | ~2.1 GB |

How to read it:
- **Low DER even from a single far-field mic**: 5.5-9.2% in the small and medium rooms. These meetings have little
  overlap (1.4-9%). The segment edges also match the human ones better than on AMI: missed speech is only 1.6-5.9%.
- **cpCER is about twice the plain CER whenever speakers are confused.** A character given to the wrong speaker
  counts twice: once as a deletion for the real speaker and once as an insertion for the wrong one. In S_R004S01C01,
  where all 5 speakers were found, cpCER is 9.9%.
- **The large room is the weak spot.** The speaker linker split 6 people into 11 labels (10% confusion). Speaker
  embeddings from a distant, echoey single channel vary more, and the 0.50 linking threshold is the same one used
  everywhere. A per-room threshold, or clustering to a target speaker count, is the obvious next step. This is not
  tuned here: one threshold for every meeting.
- **Windows that stop early** happen here too, but rarely: 6 windows in 4 meetings, 52 s of audio in total (0.6% of
  154 min). Breakdown: `benchmarks/results/s23/diar/aishell4_analysis.txt`.
- The model transcribes fillers (呃, 嗯) like the references do, so keeping them in the reference does not inflate CER.

## Fix: resume at the context limit (engine)

**Cause.** Every early stop ended exactly where prompt + output reached the decoder's 2,048-token context
(1233 + 807, 1142 + 898, 1192 + 848 = 2,040). Dense back-and-forth produces many timestamp and speaker tokens per
second of audio, so the context filled before the window's audio was done. The model did not choose to stop: its
output has no end-of-sequence token and ends mid-token.

**Fix** (`runtime/engine/moss_td_engine.cc`). If a window's output does not end with EOS, keep only its closed
segments and end the window at the last closed timestamp. The next window starts there and re-decodes the rest with a
fresh context. There is no extra pass: the cut only moves where the next window begins. A guard (a window must advance
at least 10 s) prevents loops; `--no-resume 1` restores the old behaviour.

| EN2002a (35.7 min, 27% overlapped) | before | with resume |
| --- | --- | --- |
| windows / resumed | 26 / 0 | 28 / 11 |
| audio left untranscribed | 117 s (5.5%) | **0 s** |
| DER (missed) | 32.4% (31.2%) | **28.2% (26.8%)** |
| cpWER | 29.5% | **25.8%** |
| WER ignoring speakers | 30.6% | **26.8%** |
| speed | 0.81× real time | 0.84× real time |

| L_R003S01C02 (large room, Mandarin) | before | with resume |
| --- | --- | --- |
| windows / resumed | 29 / 0 | 30 / 6 |
| audio left untranscribed | 35 s | **0 s** |
| CER ignoring speakers | 22.4% | **21.6%** |
| missed speech | 5.9% | 5.3% |
| speaker confusion | 10.1% | 12.0% |
| DER / cpCER | 19.1% / 43.7% | 20.3% / 46.1% |

On the large-room meeting, more of the transcript was recovered, but speaker confusion went up. The shifted
windows produced different speaker units, and linking in this room is unstable (see the next section). This is
embedding noise, not lost content, so resume stays on. Logs: `benchmarks/results/s23/diar/resume/`. The other
meetings had 0-2 early stops (≤ 12 s) and were not rerun; their rows are from the engine before the fix.

## Attempted: better speaker linking (no change shipped)

The large-room meeting has 10% speaker confusion. To find which stage causes it, `benchmarks/eval/relink.py` replays
the engine's linking offline on the dumped unit embeddings (the port reproduces the engine's output exactly), and
an oracle gives every (window, local speaker) unit its true majority speaker:

| meeting | confusion, engine | confusion, oracle linking |
| --- | --- | --- |
| L_R003S01C02 (large room) | 10.1% | 2.6% |
| S_R003S01C01 | 6.3% | 0.5% |
| EN2002a | 1.0% | 0.8% |

So the model's own speaker tags within a window are mostly right; linking across windows causes the confusion.
The speaker embeddings are the limit: in the large room, units of the same speaker average cosine 0.51 and units of
different speakers 0.27, with wide overlap (10th percentile of same-speaker 0.16; 90th percentile of different-speaker 0.50).
Many units hold only 1-3 s of speech.

A sweep over 30+ settings on all 8 meetings found nothing that helps the large room without hurting others: linking
thresholds 0.40-0.60, folding of small clusters, and clustering only long units then assigning short ones with
centroid refinement. The best large-room setting (18.0% vs 19.1%) raised S_R004S01C01 from 5.5% to 9.4%, so the
current linker stays. The next lever is a better embedding (cleaner audio per unit, or a stronger speaker model),
not clustering.

## Reproduce

```
python benchmarks/eval/diar_prep.py ami IS1009a ES2004a TS3003a EN2002a      # needs data/ami/* (see docstring)
python benchmarks/eval/diar_prep.py aishell4 S_R003S01C01 S_R004S01C01 M_R003S01C01 L_R003S01C02
adb push data/diar/<set>/<m>/audio.wav /data/local/tmp/moss/diar/<set>_<m>.wav
adb shell "cd /data/local/tmp/moss && setsid nohup sh phone_diar.sh <set>_<m> ... > diar.out 2>&1 < /dev/null &"
python benchmarks/eval/score_diar.py --set ami --meeting IS1009a benchmarks/results/s23/diar/ami_IS1009a.txt
python benchmarks/eval/diar_analyze.py --set ami IS1009a ES2004a TS3003a EN2002a
python benchmarks/eval/relink.py --sweep        # offline linking replay (needs the --dump-units files)
```

Run it detached with `setsid`. A plain `nohup` run was killed when the USB cable was unplugged.
