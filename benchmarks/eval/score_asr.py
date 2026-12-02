"""Score on-device ASR runs (jsonl from litertlm_audio_bench --jsonl) against FLEURS references.

python benchmarks/eval/score_asr.py --lang cmn_hans_cn run_moss.jsonl run_gemma3n.jsonl ...

Metric: CER for Chinese (characters), WER for English (words), corpus-level (total edits / total reference units).
Same normalization for every system. Two columns:
  raw  : MOSS-TD's [timestamps]/[Sxx] tags removed, NFKC, lowercase, punctuation removed, Traditional -> Simplified.
  norm : raw + (zh) Chinese numerals -> digits on both sides (cn2an) and the reference's parenthesized Latin-script
         glosses dropped, e.g. "埃德·戴维 (Ed Davey)" (not spoken); (en) Whisper's EnglishTextNormalizer
         (numbers, contractions, spellings), the standard for English ASR WER.
Also reports latency and failures.
"""
import argparse
import json
import os
import re
import statistics
import unicodedata
import warnings

warnings.filterwarnings("ignore", module="cn2an")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
TAG = re.compile(r"\[(?:\d+(?:\.\d+)?|S\d+)\]")
try:
    import opencc
    _T2S = opencc.OpenCC("t2s")
    t2s = _T2S.convert
except Exception:  # noqa: BLE001
    t2s = None


def response_text(resp):
    if isinstance(resp, dict):
        c = resp.get("content", "")
        if isinstance(c, list):
            return "".join(x.get("text", "") for x in c if isinstance(x, dict))
        return str(c)
    return str(resp)


GLOSS = re.compile(r"[\(（][^\)）一-鿿]*[A-Za-z][^\)）一-鿿]*[\)）]")
_EN_NORM = None


def en_norm(s):
    global _EN_NORM
    if _EN_NORM is None:
        from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
        _EN_NORM = EnglishTextNormalizer({})
    return _EN_NORM(s)


def normalize_full(s, zh, is_ref):
    """'norm' column: numerals/glosses (zh) or Whisper English normalization (en), then the raw normalization."""
    s = TAG.sub(" ", s)
    if zh:
        import cn2an
        if is_ref:
            s = GLOSS.sub(" ", s)
        if t2s:
            s = t2s(s)
        try:
            s = cn2an.transform(s, "cn2an")
        except Exception:  # noqa: BLE001
            pass
        return normalize(s, zh)
    return normalize(en_norm(s), zh)


def normalize(s, zh):
    s = TAG.sub(" ", s)
    s = unicodedata.normalize("NFKC", s).lower()
    if zh and t2s:
        s = t2s(s)
    s = "".join(" " if unicodedata.category(ch)[0] in "PS" else ch for ch in s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def units(s, zh):
    return [c for c in s if not c.isspace()] if zh else s.split()


def edits(r, h):
    prev = list(range(len(h) + 1))
    for i, x in enumerate(r, 1):
        cur = [i] + [0] * len(h)
        for j, y in enumerate(h, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--show", type=int, default=0, help="print N worst clips per system")
    ap.add_argument("--json-out", help="append one summary line per system to this jsonl")
    ap.add_argument("runs", nargs="+")
    a = ap.parse_args()
    zh = a.lang.startswith("cmn")
    refs = {}
    with open(os.path.join(ROOT, "data/fleurs/eval", a.lang, "refs.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            refs[str(r["id"])] = r
    metric = "CER" if zh else "WER"
    if zh and t2s is None:
        print("note: opencc not installed, no Traditional->Simplified mapping")
    print(f"{'system':34s} {metric + ' raw':>9s} {metric + ' norm':>9s} {'clips':>6s} {'fail':>5s} "
          f"{'lat mean':>9s} {'lat p50':>8s} {'RTF':>6s}")
    summary = []
    for path in a.runs:
        E = N = E2 = N2 = fails = 0
        lats, secs, worst = [], 0.0, []
        with open(path, encoding="utf-8") as f:
            for line in f:
                j = json.loads(line)
                cid = os.path.splitext(os.path.basename(j["wav"]))[0]
                ref = refs[cid]
                rtxt = ref["raw"] if zh else ref["norm"]
                ru = units(normalize(rtxt, zh), zh)
                ru2 = units(normalize_full(ref["raw"], zh, True), zh)
                if "error" in j:
                    fails += 1
                    E += len(ru); N += len(ru); E2 += len(ru2); N2 += len(ru2)
                    continue
                htxt = response_text(j["response"])
                hu = units(normalize(htxt, zh), zh)
                hu2 = units(normalize_full(htxt, zh, False), zh)
                e, e2 = edits(ru, hu), edits(ru2, hu2)
                E += e; N += len(ru); E2 += e2; N2 += len(ru2)
                lats.append(j["latency_s"]); secs += ref["seconds"]
                worst.append((e2 / max(1, len(ru2)), cid, ("".join(hu2) if zh else " ".join(hu2)),
                              ("".join(ru2) if zh else " ".join(ru2))))
        name = os.path.splitext(os.path.basename(path))[0]
        lm = statistics.mean(lats) if lats else float("nan")
        p50 = statistics.median(lats) if lats else float("nan")
        rtf = sum(lats) / secs if secs else float("nan")
        med = statistics.median(w[0] for w in worst) if worst else float("nan")
        runaway = sum(1 for w in worst if w[0] > 1.0)  # more edits than reference units: loops / hallucinated runs
        print(f"{name:34s} {100 * E / max(1, N):8.2f}% {100 * E2 / max(1, N2):8.2f}% {len(lats) + fails:6d} "
              f"{fails:5d} {lm:8.2f}s {p50:7.2f}s {rtf:6.3f}   clip-median {100 * med:.1f}%, runaway {runaway}")
        for w in sorted(worst, reverse=True)[: a.show]:
            print(f"    {w[0]:.2f} {w[1]}\n      hyp: {w[2][:110]}\n      ref: {w[3][:110]}")
        summary.append({"system": name, "lang": a.lang, f"{metric.lower()}_raw": round(100 * E / max(1, N), 2),
                        f"{metric.lower()}_norm": round(100 * E2 / max(1, N2), 2), "clips": len(lats) + fails,
                        "fail": fails, "clip_median": round(100 * med, 2), "runaway": runaway,
                        "lat_mean_s": round(lm, 2), "lat_p50_s": round(p50, 2), "rtf": round(rtf, 3)})
    if a.json_out:
        with open(a.json_out, "a", encoding="utf-8") as f:
            for s in summary:
                f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
