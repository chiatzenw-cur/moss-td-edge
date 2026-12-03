# MOSS-TD-Edge_v2.litertlm in Google AI Edge Gallery (2026-12-03)

Samsung Galaxy S23+ (SM8550, 8 GB), stock Google AI Edge Gallery from the Play Store, Audio Scribe task.
Phone in normal use (messaging and other apps open, not cleared before the runs).

Clip: `meeting_zh_5spk_26s.wav`, AISHELL-4 meeting S_R004S01C01, 4.0-30.3 s (26.3 s, single far-field channel,
16 kHz mono). Five people introduce themselves in 9 s, then the manager speaks. Picked as the 30 s window of that
meeting with the most speakers and turns: a demo clip, not a benchmark sample. AISHELL-4 is CC BY-SA 4.0
(Fu et al., 2021); this cut is shared under the same license.

## MOSS-TD-Edge_v2.litertlm (local import: audio on, TopK 1, temperature 0, max tokens 1024), CPU

| init | TTFT | prefill | decode | tokens in / out | RAM | total |
|---|---|---|---|---|---|---|
| 2.9 s | 8.1 s | 165.5 tok/s | 21.5 tok/s | 414 / 173 | 1.69 GB | 16.1 s |

Output (times relative to the cut; the human label for the first turn starts at 1.86 s):

```
[1.92][S01]零零幺楼层主管。[3.44][5.62][S02]零零六女装。[6.92][7.48][S03]零零七男装。[8.84][9.21][S04]零零八童装。
[10.35][10.64][S05]零零九鞋帽。[11.84][13.48][S01]就是今天咱简单开一个早会，呃。[17.82][18.55][S01]嗯把上个季度的咱咱这个呃销售的情况，呃咱简单大家都说一下。[25.51]
```

All five speakers are separated and the text matches the C++ engine on the same audio.

Re-run for the recording (same session, model cached: init 540 ms) with the English prompt "Write down exactly what is said
in this audio.": identical output, TTFT 8.5 s, prefill 155.9 tok/s, decode 21.9 tok/s, 414 / 173 tokens, RAM 1.51 GB,
16.4 s total. (The first run's text prompt had been garbled by the phone's pinyin keyboard; MOSS-TD's template ignores
the text item, so the output did not change.) Files: `moss_v2_meeting_result.png`, `moss_v2_meeting.mp4` (repo size),
`docs/media/moss_v2_gallery_meeting.mp4` (720 px, for sharing).

## Gemma-4-E4B-it (Gallery download, Gallery defaults: GPU)

- Selecting it shows Gallery's "Memory Warning" dialog.
- Attempt 1: Gallery was killed by Android right after the model loaded. `dumpsys activity exit-info`:
  `reason=3 (LOW_MEMORY)`, importance 100 (foreground), 19:49:14.
- Attempt 2 (fresh app start): init 22.3 s, 0.84 GB `MemAvailable` left after load. Meeting clip: TTFT 12.1 s,
  prefill 367.4 tok/s, decode 5.8 tok/s, 669 / 285 tokens, **RAM 4.06 GB**. Gallery was killed again
  (`LOW_MEMORY`, 19:55:11) shortly after the answer finished.
- This run had no text prompt (the keyboard problem above), so Gemma summarised the meeting instead of transcribing
  it. That output is not used as an accuracy result. Gemma's accuracy is compared in the FLEURS head-to-head
  (same stock LiteRT-LM runtime, C API, with an explicit transcription prompt): `benchmarks/results/s23/asr/`.
  Files: `gemma4_e4b_meeting_no_prompt.png`, `gemma4_e4b_meeting_no_prompt.mp4`.

Not run in Gallery: Gemma-3n-E2B, and the FLEURS clips (covered by the C API benchmark).
