"""Replay the engine's speaker linking offline on its --dump-units output, to tune linking without the phone.

python benchmarks/eval/relink.py --sweep     (all meetings: DER for a grid of linking settings)
python benchmarks/eval/relink.py --set aishell4 --meeting L_R003S01C02 --thr 0.5 --min-sec 8 --show

cluster() is a line-by-line port of cluster_units() in runtime/engine/moss_td_engine.cc (constrained agglomerative
clustering + folding of tiny clusters). Hypotheses are rebuilt from the dumped segments with the new labels and
scored with score_diar's DER (same collar/UEM).
"""
import argparse
import json
import os
import sys

import numpy as np
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_diar import ROOT, read_rttm, read_uem  # noqa: E402

MEETINGS = [("ami", m) for m in ("IS1009a", "ES2004a", "TS3003a", "EN2002a")] + \
           [("aishell4", m) for m in ("S_R003S01C01", "S_R004S01C01", "M_R003S01C01", "L_R003S01C02")]


def cluster(units, thr, min_sec=8.0, penalty=0.35, min_frac=0.0):
    keys = [i for i, u in enumerate(units) if u["emb"]]
    n = len(keys)
    cl = [[k] for k in keys]
    ce = [np.asarray(units[k]["emb"], dtype=np.float64) for k in keys]
    cn = [1] * n
    alive = [True] * n

    def constrained(a, b):
        return any(units[u]["win"] == units[v]["win"] and units[u]["local"] != units[v]["local"]
                   for u in cl[a] for v in cl[b])

    while True:
        bi = bj = -1
        best = thr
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
    total = sum(dur[i] for i in range(n) if alive[i])
    small = max(min_sec, min_frac * total)
    tiny = sorted([i for i in range(n) if alive[i] and dur[i] < small], key=lambda i: dur[i])
    any_big = any(alive[i] and dur[i] >= small for i in range(n))
    for i in tiny:
        if not any_big:
            break
        cand = [(float(ce[i] @ ce[j]), j) for j in range(n)
                if alive[j] and j != i and dur[j] >= small and not constrained(i, j)]
        if not cand:
            continue
        _, bj = max(cand)
        cl[bj] += cl[i]
        alive[i] = False
    gid = [-1] * len(units)
    g = 0
    for i in range(n):
        if alive[i]:
            for u in cl[i]:
                gid[u] = g
            g += 1
    return gid, g


def cluster2(units, thr, min_unit=6.0, min_sec=8.0, penalty=0.35, refine=3):
    """Variant: agglomerate only reliable units (>= min_unit s of speech), attach short units to the nearest
    cluster afterwards, then re-assign every unit to its best centroid a few times (k-means style)."""
    big = [i for i, u in enumerate(units) if u["emb"] and u["dur"] >= min_unit]
    if len(big) < 2:
        return cluster(units, thr, min_sec, penalty)
    sub = [units[i] for i in big]
    g_sub, g = cluster(sub, thr, min_sec, penalty)
    gid = [-1] * len(units)
    for j, i in enumerate(big):
        gid[i] = g_sub[j]
    E = {i: np.asarray(u["emb"], dtype=np.float64) for i, u in enumerate(units) if u["emb"]}

    def cents():
        c = {}
        for i, k in enumerate(gid):
            if k >= 0 and i in E:
                c.setdefault(k, np.zeros_like(E[i]))
                c[k] = c[k] + E[i] * units[i]["dur"]
        return {k: v / (np.linalg.norm(v) + 1e-12) for k, v in c.items()}

    def ok(i, k):  # cannot share a label with a different local speaker of the same window
        return not any(gid[j] == k and units[j]["win"] == units[i]["win"] and units[j]["local"] != units[i]["local"]
                       for j in range(len(units)) if j != i)

    for it in range(1 + refine):
        C = cents()
        order = [i for i in E if gid[i] < 0] if it == 0 else sorted(E, key=lambda i: units[i]["dur"])
        for i in order:
            best = sorted(((float(E[i] @ C[k]), k) for k in C), reverse=True)
            old = gid[i]
            gid[i] = -1
            for s, k in best:
                if ok(i, k):
                    gid[i] = k
                    break
            if gid[i] < 0:
                gid[i] = old
    used = sorted({k for k in gid if k >= 0})
    remap = {k: n for n, k in enumerate(used)}
    return [remap[k] if k >= 0 else -1 for k in gid], len(used)


def load(set_, m):
    with open(os.path.join(ROOT, "build/units", f"{set_}_{m}_units.json"), encoding="utf-8") as f:
        return json.load(f)


def relabel(d, gid):
    idx = {(u["win"], u["local"]): i for i, u in enumerate(d["units"])}
    out = []
    for s in d["segments"]:
        i = idx.get((s["win"], s["local"]))
        out.append((s["start"], s["end"], f"S{gid[i] + 1:02d}" if i is not None and gid[i] >= 0 else "S99", s["text"]))
    return out


def der(set_, m, segs):
    d = os.path.join(ROOT, "data/diar", set_, m)
    ref, uem = read_rttm(os.path.join(d, "ref.rttm")), read_uem(os.path.join(d, "ref.uem"))
    hyp = Annotation()
    for i, (s, e, spk, _) in enumerate(segs):
        if e > s:
            hyp[Segment(s, e), i] = spk
    c = DiarizationErrorRate(collar=0.5, skip_overlap=False)(ref, hyp, uem=uem, detailed=True)
    return 100 * c["diarization error rate"], 100 * c["confusion"] / c["total"], len(set(ref.labels()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--set")
    ap.add_argument("--meeting")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--min-sec", type=float, default=8.0)
    ap.add_argument("--min-frac", type=float, default=0.0)
    ap.add_argument("--write")
    a = ap.parse_args()
    if a.sweep:
        grid = [("base", 0.5, 0, 0)] + [("v2", t, mu, rf) for t in (0.45, 0.5, 0.55, 0.6) for mu in (4, 6, 10)
                                         for rf in (0, 3)]
        data = {k: load(*k) for k in MEETINGS}
        print("alg  thr  min_unit refine | " + " ".join(f"{m[:10]:>12s}" for _, m in MEETINGS) + " | mean DER")
        for alg, t, mu, rf in grid:
            row = []
            for k in MEETINGS:
                if alg == "base":
                    gid, g = cluster(data[k]["units"], t)
                else:
                    gid, g = cluster2(data[k]["units"], t, mu, refine=rf)
                dd, cf, nref = der(*k, relabel(data[k], gid))
                row.append((dd, g, nref))
            print(f"{alg:4s} {t:.2f} {mu:5.0f} {rf:6d} | " + " ".join(f"{dd:6.2f}({g:2d}/{nr})" for dd, g, nr in row)
                  + f" | {np.mean([r[0] for r in row]):6.2f}", flush=True)
        return
    d = load(a.set, a.meeting)
    gid, g = cluster(d["units"], a.thr, a.min_sec, min_frac=a.min_frac)
    segs = relabel(d, gid)
    dd, cf, nref = der(a.set, a.meeting, segs)
    print(f"{a.set} {a.meeting}: {g} speakers (ref {nref}), DER {dd:.2f}, confusion {cf:.2f}")
    if a.write:
        with open(a.write, "w", encoding="utf-8") as f:
            for s, e, spk, t in segs:
                f.write(f"[{s:7.2f} - {e:7.2f}] {spk:<5s} {t}\n")


if __name__ == "__main__":
    main()
