"""Where does missed speech come from? Breakdown for engine meeting transcripts scored by score_diar.py.

python benchmarks/eval/diar_analyze.py --set ami IS1009a ES2004a ... [--hyp-dir benchmarks/results/s23/diar]

Per meeting: share of reference speech that is overlapped; reference speech with no hypothesis segment at all, split
into single-speaker vs overlapped regions and into small edge gaps (<3 s) vs long gaps; windows where the model stopped
mid-segment (unclosed timestamp, printed as end -1.00) and how much of the window was left untranscribed.
"""
import argparse
import os
import re
import sys

from pyannote.core import Segment, Timeline

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_diar import ROOT, read_hyp, read_rttm, read_uem  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["ami", "aishell4"])
    ap.add_argument("--hyp-dir", default=os.path.join(ROOT, "benchmarks/results/s23/diar"))
    ap.add_argument("meetings", nargs="+")
    a = ap.parse_args()
    for m in a.meetings:
        d = os.path.join(ROOT, "data/diar", a.set, m)
        ref, uem = read_rttm(os.path.join(d, "ref.rttm")), read_uem(os.path.join(d, "ref.uem"))
        base = os.path.join(a.hyp_dir, f"{a.set}_{m}")
        segs = read_hyp(base + ".txt")
        hyp = Timeline([Segment(s, e) for s, e, _, _ in segs if e > s]).support()
        speech = ref.get_timeline().support().crop(uem)
        ov = ref.get_overlap().crop(uem)
        single = speech.extrude(ov)
        unc = speech.extrude(hyp)
        long_gap = sum(x.duration for x in unc if x.duration >= 3)
        wins = [tuple(map(float, w)) for w in
                re.findall(r"\[win \d+\] ([\d.]+)-([\d.]+) s", open(base + ".log", encoding="utf-8").read())]
        trunc = [(s, next(b for w0, b in wins if w0 <= s < b)) for s, e, _, _ in segs if e < 0]
        lost = sum(b - s for s, b in trunc)
        sp = speech.duration()
        print(f"{a.set} {m}: speech {sp / 60:.1f} min, overlapped {100 * ov.duration() / sp:.1f}%")
        print(f"  speech with no hypothesis: {unc.duration():.0f} s ({100 * unc.duration() / sp:.1f}%)"
              f" = single-speaker {single.extrude(hyp).duration():.0f} s + overlapped {ov.extrude(hyp).duration():.0f} s;"
              f" {len(unc)} pieces, {long_gap:.0f} s in gaps >= 3 s")
        print(f"  windows stopped mid-segment: {len(trunc)}, audio left untranscribed {lost:.0f} s"
              f" ({100 * lost / uem.duration():.1f}% of meeting)"
              + "".join(f"\n    at {s:.1f} s, window ends {b:.1f} s" for s, b in trunc))


if __name__ == "__main__":
    main()
