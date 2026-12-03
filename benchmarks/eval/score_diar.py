"""Speaker-attributed scoring of a long-audio transcript against a human-labeled meeting.

python benchmarks/eval/score_diar.py --set ami --meeting ES2004a hyp.txt [--json-out summary.jsonl]

Hypothesis: the engine's transcript lines "[  10.86 -   14.52] S01   text" (absolute times, meeting-level speakers).
Metrics:
  DER  pyannote.metrics DiarizationErrorRate, collar 0.25 s each side (collar=0.5), overlap scored, within the UEM;
       reported with its parts (missed speech, false alarm, speaker confusion).
  cpWER (en) / cpCER (zh)  concatenated minimum-permutation error rate: per-speaker texts concatenated in time
       order, hypothesis speakers assigned to reference speakers by min total edit distance (Hungarian, unmatched
       speakers vs empty), errors / reference units. Also plain WER/CER of all text ignoring speakers (lower bound).
Normalization as in score_asr.py (Whisper EN normalizer; zh: t2s, numerals -> digits, punctuation removed).
"""
import argparse
import json
import os
import re
import sys

import numpy as np
from pyannote.core import Annotation, Segment, Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
from rapidfuzz.distance import Levenshtein
from scipy.optimize import linear_sum_assignment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_asr import normalize_full, units  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
# end is -1.00 when the model stopped before closing the segment: the text still counts, the span does not (DER)
LINE = re.compile(r"^\[\s*([\d.]+)\s*-\s*(-?[\d.]+)\]\s+(S\d+)\s+(.*)$")


def read_hyp(path):
    segs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = LINE.match(line.rstrip("\n"))
            if m:
                segs.append((float(m.group(1)), float(m.group(2)), m.group(3), m.group(4)))
    return segs


def read_rttm(path):
    ann = Annotation()
    with open(path) as f:
        for line in f:
            p = line.split()
            if p and p[0] == "SPEAKER":
                a, d = float(p[3]), float(p[4])
                if d > 0:
                    ann[Segment(a, a + d), len(ann)] = p[7]
    return ann


def read_uem(path):
    tl = Timeline()
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 4:
                tl.add(Segment(float(p[2]), float(p[3])))
    return tl


def cp_error(ref_texts, hyp_texts, zh):
    ref = {k: units(normalize_full(v, zh, True), zh) for k, v in ref_texts.items()}
    hyp = {k: units(normalize_full(v, zh, False), zh) for k, v in hyp_texts.items()}
    vocab = {}

    def enc(u):  # map units (words or chars) to single code points so rapidfuzz works on unit sequences
        return "".join(chr(0xE000 + vocab.setdefault(t, len(vocab))) if not zh else t for t in u)

    rk, hk = sorted(ref), sorted(hyp)
    R = [enc(ref[k]) for k in rk]
    H = [enc(hyp[k]) for k in hk]
    n = max(len(R), len(H))
    R += [""] * (n - len(R))
    H += [""] * (n - len(H))
    cost = np.array([[Levenshtein.distance(r, h) for h in H] for r in R])
    ri, hi = linear_sum_assignment(cost)
    n_ref = sum(len(ref[k]) for k in rk)
    mapping = {hk[j]: (rk[i] if i < len(rk) else None) for i, j in zip(ri, hi) if j < len(hk)}
    return cost[ri, hi].sum() / max(1, n_ref), n_ref, mapping, len(rk), len(hk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["ami", "aishell4"])
    ap.add_argument("--meeting", required=True)
    ap.add_argument("--system", default="moss-td-edge")
    ap.add_argument("--json-out")
    ap.add_argument("hyp")
    a = ap.parse_args()
    zh = a.set == "aishell4"
    d = os.path.join(ROOT, "data/diar", a.set, a.meeting)
    ref = read_rttm(os.path.join(d, "ref.rttm"))
    uem = read_uem(os.path.join(d, "ref.uem"))
    segs = read_hyp(a.hyp)
    hyp = Annotation()
    for i, (s, e, spk, _) in enumerate(segs):
        if e > s:
            hyp[Segment(s, e), i] = spk
    metric = DiarizationErrorRate(collar=0.5, skip_overlap=False)
    comp = metric(ref, hyp, uem=uem, detailed=True)
    tot = comp["total"]
    der = comp["diarization error rate"]
    with open(os.path.join(d, "ref_text.json"), encoding="utf-8") as f:
        ref_texts = json.load(f)
    hyp_texts = {}
    for s, e, spk, t in segs:
        hyp_texts.setdefault(spk, []).append(t)
    hyp_texts = {k: (" " if not zh else "").join(v) for k, v in hyp_texts.items()}
    cp, n_ref, mapping, n_rs, n_hs = cp_error(ref_texts, hyp_texts, zh)
    # speaker-agnostic error (all hyp text in time order vs ref_all.txt, all reference text in time order): how much of cp error is attribution
    with open(os.path.join(d, "ref_all.txt"), encoding="utf-8") as f:
        ref_all = f.read()
    flat, _, _, _, _ = cp_error({"all": ref_all},
                                {"all": (" " if not zh else "").join(t for *_, t in segs)}, zh)
    unit = "CER" if zh else "WER"
    res = {"set": a.set, "meeting": a.meeting, "system": a.system,
           "minutes": round(uem.duration() / 60, 1), "ref_speakers": n_rs, "hyp_speakers": n_hs,
           "DER": round(100 * der, 2), "missed": round(100 * comp["missed detection"] / tot, 2),
           "false_alarm": round(100 * comp["false alarm"] / tot, 2),
           "confusion": round(100 * comp["confusion"] / tot, 2),
           f"cp{unit}": round(100 * cp, 2), f"{unit}_no_speakers": round(100 * flat, 2), "ref_units": n_ref}
    print(json.dumps(res, ensure_ascii=False))
    if a.json_out:
        with open(a.json_out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
