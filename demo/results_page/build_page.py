"""Fill the results page template from the scored data (no hand-typed meeting numbers).

python demo/results_page/build_page.py --lanes build/lanes.json --resume-note "..." --resume-row "..."
Reads benchmarks/results/s23/diar/summary.jsonl and the engine logs for RTF; writes demo/results_page/index.html.
"""
import argparse
import json
import os
import re
from decimal import ROUND_HALF_UP, Decimal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
D = os.path.join(ROOT, "benchmarks/results/s23/diar")
ORDER = [("aishell4", "S_R004S01C01"), ("aishell4", "M_R003S01C01"), ("aishell4", "S_R003S01C01"),
         ("aishell4", "L_R003S01C02"), ("ami", "ES2004a"), ("ami", "IS1009a"), ("ami", "TS3003a"), ("ami", "EN2002a")]
LABEL = {"aishell4": "Mandarin, far-field", "ami": "English"}
ROOM = {"S": "small room", "M": "medium room", "L": "large room"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", required=True)
    ap.add_argument("--resume-note", required=True)
    ap.add_argument("--resume-row", required=True)
    ap.add_argument("--summary", default=os.path.join(D, "summary.jsonl"))
    a = ap.parse_args()
    rows = {}
    for line in open(a.summary, encoding="utf-8"):
        r = json.loads(line)
        rows[(r["set"], r["meeting"])] = r  # last row per meeting wins
    src = {k: D for k in rows}
    rs = os.path.join(D, "resume", "summary.jsonl")  # reruns with the resume fix replace the original rows
    if os.path.exists(rs):
        for line in open(rs, encoding="utf-8"):
            r = json.loads(line)
            rows[(r["set"], r["meeting"])] = r
            src[(r["set"], r["meeting"])] = os.path.join(D, "resume")
    meet = []
    for k in ORDER:
        r = rows[k]
        log = open(os.path.join(src[k], f"{k[0]}_{k[1]}.log"), encoding="utf-8").read()
        rtf = float(re.findall(r"rtf=([\d.]+)", log)[-1])
        cp = r.get("cpCER", r.get("cpWER"))
        flat = r.get("CER_no_speakers", r.get("WER_no_speakers"))
        name = f"{k[1]} · {LABEL[k[0]]}" + (f", {ROOM[k[1][0]]}" if k[0] == "aishell4" else "")
        pct = lambda v: f"{Decimal(str(v)).quantize(Decimal('0.1'), ROUND_HALF_UP)}%"  # same rounding as the docs
        meet.append([name, f'{r["minutes"]:.1f}', f'{r["ref_speakers"]} / {r["hyp_speakers"]}', pct(r["DER"]),
                     pct(r["confusion"]), pct(cp), pct(flat), f"{rtf:.2f}"])
    html = open(os.path.join(os.path.dirname(__file__), "template.html"), encoding="utf-8").read()
    lanes = open(a.lanes, encoding="utf-8").read()
    for key, val in (("__LANES__", lanes), ("__MEET__", json.dumps(meet, ensure_ascii=False))):
        html = html.replace(key, val.replace("</", "<\\/"))
    html = html.replace("__RESUME_NOTE__", a.resume_note).replace("__RESUME_ROW__", a.resume_row)
    left = re.findall(r"__[A-Z_]+__", html)
    assert not left, f"unfilled placeholders: {left}"
    out = os.path.join(os.path.dirname(__file__), "index.html")
    open(out, "w", encoding="utf-8").write(html)
    print("wrote", out, len(html), "bytes")


if __name__ == "__main__":
    main()
