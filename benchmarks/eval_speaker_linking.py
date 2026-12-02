"""Score cross-window speaker linking against a reference transcript, and sweep the link threshold offline.

Input: the engine's --dump-units JSON (segments with window/local speaker + unit embeddings) and a reference
transcript in MOSS-TD format "[t][Sxx]text[t]..." with global speaker labels.
Metric: time-weighted speaker accuracy = speech time whose global hypothesis speaker maps (optimal 1:1, Hungarian)
to the reference speaker it overlaps most. Also reports #speakers found vs reference.
Clustering below is a line-for-line port of cluster_units() in runtime/engine/moss_td_engine.cc.

python benchmarks/eval_speaker_linking.py units.json reference.txt [--sweep]
"""
import argparse
import json
import re

import numpy as np
from scipy.optimize import linear_sum_assignment

SEG_RE = re.compile(r"\[(\d+(?:\.\d+)?)\](?:\[(S\d+)\])?([^\[]*)\[(\d+(?:\.\d+)?)\]")


def parse_ref(text):
    out, pos = [], 0
    while True:
        m = SEG_RE.search(text, pos)
        if not m:
            break
        if m.group(2) and m.group(3).strip():
            out.append((float(m.group(1)), float(m.group(4)), m.group(2)))
        pos = m.end() - len(m.group(4)) - 2  # the end stamp may start the next segment
    return out


def cluster(units, thr, penalty=0.35, min_unit_s=8.0):
    keys = [i for i, u in enumerate(units) if u["emb"]]
    n = len(keys)
    cl = [[k] for k in keys]
    ce = [np.asarray(units[k]["emb"], np.float64) for k in keys]
    cn = [1] * n
    alive = [True] * n

    def constrained(a, b):
        return any(units[u]["win"] == units[v]["win"] and units[u]["local"] != units[v]["local"]
                   for u in cl[a] for v in cl[b])

    while True:
        best, bi, bj = thr, -1, -1
        for i in range(n):
            if not alive[i]:
                continue
            for j in range(i + 1, n):
                if alive[j]:
                    eff = float(ce[i] @ ce[j]) - (penalty if constrained(i, j) else 0.0)
                    if eff > best:
                        best, bi, bj = eff, i, j
        if bi < 0:
            break
        cl[bi] += cl[bj]
        v = ce[bi] * cn[bi] + ce[bj] * cn[bj]
        ce[bi] = v / (np.linalg.norm(v) + 1e-12)
        cn[bi] += cn[bj]
        alive[bj] = False
    dur = [sum(units[u]["dur"] for u in cl[i]) for i in range(n)]
    big = [i for i in range(n) if alive[i] and dur[i] >= min_unit_s]
    for i in sorted([i for i in range(n) if alive[i] and dur[i] < min_unit_s], key=lambda i: dur[i]):
        if not big:
            break
        cands = [(float(ce[i] @ ce[j]), j) for j in big if j != i and alive[j] and not constrained(i, j)]
        if cands:
            _, j = max(cands)
            cl[j] += cl[i]
            alive[i] = False
    gid, g = {}, 0
    for i in range(n):
        if alive[i]:
            for u in cl[i]:
                gid[u] = g
            g += 1
    return gid


def score(segs, ref):
    refspk = sorted({r[2] for r in ref})
    hyp_ids = sorted({s["g"] for s in segs if s["g"] is not None})
    M = np.zeros((len(hyp_ids), len(refspk)))
    total = 0.0
    for s in segs:
        a, b = s["start"], s["end"] if s["end"] > s["start"] else s["start"] + 1.0
        ov = {}
        for ra, rb, rs in ref:
            o = min(b, rb) - max(a, ra)
            if o > 0:
                ov[rs] = ov.get(rs, 0) + o
        if not ov or s["g"] is None:
            continue
        rs = max(ov, key=ov.get)
        M[hyp_ids.index(s["g"]), refspk.index(rs)] += b - a
        total += b - a
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / max(total, 1e-9), len(hyp_ids), len(refspk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("units")
    ap.add_argument("reference")
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    d = json.load(open(a.units, encoding="utf-8"))
    ref = parse_ref(open(a.reference, encoding="utf-8").read())
    units = d["units"]
    key = {(u["win"], u["local"]): i for i, u in enumerate(units)}

    def segs_with(gid):
        return [{"start": s["start"], "end": s["end"], "g": gid.get(key.get((s["win"], s["local"])))}
                for s in d["segments"]]

    engine = [{"start": s["start"], "end": s["end"], "g": s["global"] if s["global"] >= 0 else None}
              for s in d["segments"]]
    acc, nh, nr = score(engine, ref)
    print(f"engine output: speaker_acc={acc:.3f} speakers={nh} (ref {nr}) windows={len(d['windows'])} "
          f"units={len(units)}")
    local = [{"start": s["start"], "end": s["end"], "g": (s["win"], s["local"])} for s in d["segments"]]
    lid = sorted({s["g"] for s in local})
    for s in local:
        s["g"] = lid.index(s["g"])
    acc_l, nl, _ = score(local, ref)
    print(f"no linking (window-local ids): speaker_acc={acc_l:.3f} speakers={nl}")
    if a.sweep:
        for thr in np.arange(0.15, 0.86, 0.05):
            acc, nh, nr = score(segs_with(cluster(units, thr)), ref)
            print(f"  threshold {thr:.2f}: speaker_acc={acc:.3f} speakers={nh} (ref {nr})")


if __name__ == "__main__":
    main()
