"""Build the MOSS-TD Edge technical report (HTML -> PDF with headless Edge/Chrome, results page appended).

python docs/report/build_report.py            # writes docs/report/MOSS-TD-Edge_report.pdf
Meeting numbers are read from benchmarks/results/s23/diar/{summary.jsonl, resume/summary.jsonl}; the rest are the
ledger's measured values (benchmarks/results/ledger.md), which is also appended in full.
"""
import html
import json
import os
import re
import shutil
import subprocess
import sys
from decimal import ROUND_HALF_UP, Decimal

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "../.."))
D = os.path.join(ROOT, "benchmarks/results/s23/diar")
INK, MUTE, RULE, MINE, REF, SOFT = "#10131a", "#5a6070", "#d9dce3", "#c1121f", "#0b4f8a", "#f3f4f7"
GREY = "#9aa1ae"
e = html.escape


def pct(v, nd=1):
    return f"{Decimal(str(v)).quantize(Decimal('0.1') if nd == 1 else Decimal('0.01'), ROUND_HALF_UP)}%"


# ------------------------------------------------------------------ charts (static SVG)
def hbars(rows, width=520, unit="", maxv=None, label_w=200, bar_h=16, gap=8, fmt=None, note=None):
    """rows: (label, value, colour). Horizontal bars with value labels."""
    maxv = maxv or max(r[1] for r in rows) * 1.15
    fmt = fmt or (lambda v: f"{v:.1f}{unit}" if unit == "%" else f"{v:g}{unit}")
    h = len(rows) * (bar_h + gap) + 4
    W = width - label_w - 60
    o = [f'<svg viewBox="0 0 {width} {h}" width="{width}" xmlns="http://www.w3.org/2000/svg" font-size="10">']
    for i, (lab, v, col) in enumerate(rows):
        y = i * (bar_h + gap)
        w = max(1.5, v / maxv * W)
        o.append(f'<text x="{label_w - 8}" y="{y + bar_h - 4}" text-anchor="end" fill="{INK}">{e(lab)}</text>')
        o.append(f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" rx="1.5" fill="{col}"/>')
        o.append(f'<text x="{label_w + w + 5:.1f}" y="{y + bar_h - 4}" fill="{INK}" font-weight="600">{e(fmt(v))}</text>')
    o.append("</svg>")
    return "".join(o)


def before_after(rows, width=520, label_w=210):
    """rows: (label, before, after, unit, better='lower'|'higher'). Two bars per row, before grey, after carmine."""
    bar_h, gap = 11, 12
    h = len(rows) * (2 * bar_h + gap) + 4
    W = width - label_w - 70
    o = [f'<svg viewBox="0 0 {width} {h}" width="{width}" xmlns="http://www.w3.org/2000/svg" font-size="10">']
    for i, (lab, b, a, unit, _) in enumerate(rows):
        y = i * (2 * bar_h + gap)
        m = max(a, b) * 1.08
        o.append(f'<text x="{label_w - 8}" y="{y + bar_h + 4}" text-anchor="end" fill="{INK}">{e(lab)}</text>')
        for k, (v, col, fw) in enumerate(((b, GREY, 400), (a, MINE, 600))):
            w = max(1.5, v / m * W)
            yy = y + k * bar_h
            o.append(f'<rect x="{label_w}" y="{yy}" width="{w:.1f}" height="{bar_h - 2}" rx="1.5" fill="{col}"/>')
            o.append(f'<text x="{label_w + w + 5:.1f}" y="{yy + bar_h - 3}" fill="{INK}" font-weight="{fw}">{v:g}{e(unit)}</text>')
    o.append("</svg>")
    return "".join(o)


def stacked(rows, width=520, label_w=150, parts=(("missed", "#d98c94"), ("false alarm", "#e8c07a"), ("confusion", MINE))):
    bar_h, gap = 14, 7
    h = len(rows) * (bar_h + gap) + 22
    maxv = max(sum(r[1]) for r in rows) * 1.12
    W = width - label_w - 50
    o = [f'<svg viewBox="0 0 {width} {h}" width="{width}" xmlns="http://www.w3.org/2000/svg" font-size="10">']
    for i, (lab, vals) in enumerate(rows):
        y = i * (bar_h + gap)
        x = label_w
        o.append(f'<text x="{label_w - 8}" y="{y + bar_h - 3}" text-anchor="end" fill="{INK}">{e(lab)}</text>')
        for v, (_, col) in zip(vals, parts):
            w = v / maxv * W
            o.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar_h}" fill="{col}"/>')
            x += w
        o.append(f'<text x="{x + 5:.1f}" y="{y + bar_h - 3}" fill="{INK}" font-weight="600">{sum(vals):.1f}%</text>')
    ly = len(rows) * (bar_h + gap) + 10
    lx = label_w
    for name, col in parts:
        o.append(f'<rect x="{lx}" y="{ly - 8}" width="10" height="8" fill="{col}"/><text x="{lx + 14}" y="{ly}" fill="{MUTE}">{name}</text>')
        lx += 90
    o.append("</svg>")
    return "".join(o)


def round_breakdown():
    """One speculative round (q8, 90 s clip): verify_8 152, draft 25, logits_8 x2 34, selector 7 ms -> 4.05 tokens."""
    parts = [("verify_8 (target, 8 rows)", 152, REF), ("logits_8 ×2", 34, "#5b8fc4"), ("draft propose", 25, MINE),
             ("selector", 7, "#e8a0a6")]
    W, lw, y0 = 520, 120, 6
    tot = sum(p[1] for p in parts)
    scale = (W - lw - 60) / (4.05 * 125)
    o = [f'<svg viewBox="0 0 {W} 96" width="{W}" xmlns="http://www.w3.org/2000/svg" font-size="10">']
    o.append(f'<text x="{lw - 6}" y="{y0 + 15}" text-anchor="end" fill="{INK}">speculative round</text>')
    x = lw
    for name, v, col in parts:
        w = v * scale
        o.append(f'<rect x="{x:.1f}" y="{y0}" width="{w:.1f}" height="22" fill="{col}"/>')
        x += w
    o.append(f'<text x="{x + 5:.1f}" y="{y0 + 15}" font-weight="600" fill="{INK}">{tot} ms</text>')
    y1 = y0 + 30
    g = 4.05 * 125 * scale
    o.append(f'<text x="{lw - 6}" y="{y1 + 15}" text-anchor="end" fill="{INK}">greedy, 4.05 steps</text>')
    o.append(f'<rect x="{lw}" y="{y1}" width="{g:.1f}" height="22" fill="{GREY}"/>'
             f'<text x="{lw + g + 5:.1f}" y="{y1 + 15}" font-weight="600" fill="{INK}">≈ 506 ms</text>')
    lx, ly = lw, y1 + 44
    for name, v, col in parts:
        o.append(f'<rect x="{lx}" y="{ly - 8}" width="9" height="9" fill="{col}"/><text x="{lx + 13}" y="{ly}" fill="{MUTE}">{name} {v} ms</text>')
        lx += 13 + 6.2 * len(f"{name} {v} ms") + 12
        if lx > W - 120:
            lx, ly = lw, ly + 15
    o.append("</svg>")
    return "".join(o)


def lanes_svg():
    L = json.load(open(os.path.join(ROOT, "demo/results_page/lanes.json"), encoding="utf-8"))
    W, H, padL, padT, padB = 640, 190, 70, 18, 22
    sp = L["speakers"]
    lane = (H - padT - padB) / len(sp)
    dur = L["t1"] - L["t0"]
    x = lambda t: padL + t / dur * (W - padL - 16)
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="9.5">']
    for k in range(0, dur + 1, 30):
        X = x(k)
        mm, ss = divmod(L["t0"] + k, 60)
        o.append(f'<line x1="{X:.1f}" x2="{X:.1f}" y1="{padT - 4}" y2="{H - padB}" stroke="{RULE}"/>'
                 f'<text x="{X:.1f}" y="{H - 8}" text-anchor="middle" fill="{MUTE}">{mm}:{ss:02d}</text>')
    for i, s in enumerate(sp):
        c = padT + i * lane + lane / 2
        o.append(f'<text x="0" y="{c + 3}" fill="{INK}">Speaker {int(s.split("-")[0])}</text>')
        for a, b in L["ref"].get(s, []):
            o.append(f'<rect x="{x(a):.1f}" y="{c - 11}" width="{max(1.2, x(b) - x(a)):.1f}" height="9" rx="1" fill="{REF}"/>')
        for a, b in L["hyp"].get(s, []):
            o.append(f'<rect x="{x(a):.1f}" y="{c + 2}" width="{max(1.2, x(b) - x(a)):.1f}" height="9" rx="1" fill="{MINE}"/>')
    o.append("</svg>")
    return "".join(o)


def pipeline_svg():
    """Engine pipeline + the stock-runtime path."""
    W, H = 680, 300
    box = lambda x, y, w, h, t, sub="", fill="#fff", stroke=INK: (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="3" fill="{fill}" stroke="{stroke}" stroke-width="1"/>'
        f'<text x="{x + w / 2}" y="{y + (h / 2 if not sub else h / 2 - 4)}" text-anchor="middle" font-weight="600" fill="{INK}">{e(t)}</text>'
        + (f'<text x="{x + w / 2}" y="{y + h / 2 + 9}" text-anchor="middle" fill="{MUTE}" font-size="8.5">{e(sub)}</text>' if sub else ""))
    arr = lambda x1, y1, x2, y2: f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{INK}" marker-end="url(#a)"/>'
    o = [f'<svg viewBox="0 0 {W} {H}" width="100%" xmlns="http://www.w3.org/2000/svg" font-size="10">',
         '<defs><marker id="a" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto">'
         f'<path d="M0,0 L8,4 L0,8 z" fill="{INK}"/></marker></defs>',
         f'<text x="0" y="12" font-weight="600" fill="{MINE}">A · moss_td_engine (C++, LiteRT CompiledModel, XNNPACK, 4 threads): full product</text>']
    y = 24
    o.append(box(0, y, 92, 44, "WAV 16 kHz", "whole meeting"))
    o.append(arr(92, y + 22, 108, y + 22))
    o.append(box(108, y, 118, 44, "Window cutter", "pause-cut ~80-90 s"))
    o.append(arr(226, y + 22, 242, y + 22))
    o.append(box(242, y, 118, 44, "Native front end", "log-mel + prompt ids"))
    o.append(arr(360, y + 22, 376, y + 22))
    o.append(box(376, y, 132, 44, "Audio encoder q8", "Whisper-style, 30 s chunks"))
    o.append(arr(508, y + 22, 524, y + 22))
    o.append(box(524, y, 156, 44, "Prefill (decoder q8)", "KV cache 2,048 slots"))
    y2 = y + 66
    o.append(arr(602, y + 44, 602, y2))
    o.append(f'<rect x="300" y="{y2}" width="380" height="66" rx="3" fill="{SOFT}" stroke="{MINE}"/>')
    o.append(f'<text x="310" y="{y2 + 14}" font-weight="600" fill="{MINE}">Lossless speculative decoding (DFlash2)</text>')
    o.append(f'<text x="310" y="{y2 + 30}" fill="{INK}">draft: 5 layers on target hidden states (aux taps) → 7 proposals</text>')
    o.append(f'<text x="310" y="{y2 + 44}" fill="{INK}">target: verify_8 in one pass → accept longest greedy-equal prefix</text>')
    o.append(f'<text x="310" y="{y2 + 58}" fill="{MUTE}">output token-identical to greedy · 4-6 tokens / round</text>')
    o.append(arr(300, y2 + 33, 250, y2 + 33))
    o.append(box(110, y2 + 11, 140, 44, "Parser + resume", "[t][Sxx]text[t]; no EOS → cut"))
    o.append(f'<path d="M180,{y2 + 11} L180,{y + 52} L167,{y + 52} L167,{y + 44}" fill="none" stroke="{MINE}" stroke-dasharray="3 3" marker-end="url(#a)"/>')
    o.append(f'<text x="186" y="{y + 61}" fill="{MINE}" font-size="8.5">next window starts at last closed timestamp</text>')
    y3 = y2 + 84
    o.append(arr(180, y2 + 55, 180, y3))
    o.append(box(110, y3, 140, 40, "Speaker units", "(window, local speaker)"))
    o.append(arr(250, y3 + 20, 266, y3 + 20))
    o.append(box(266, y3, 150, 40, "WeSpeaker ResNet34", "Kaldi fbank in C++"))
    o.append(arr(416, y3 + 20, 432, y3 + 20))
    o.append(box(432, y3, 140, 40, "Constrained AHC", "cannot-link penalty 0.35"))
    o.append(arr(572, y3 + 20, 588, y3 + 20))
    o.append(box(588, y3, 92, 40, "Transcript", "global S01..Sn"))
    yb = y3 + 58
    o.append(f'<text x="0" y="{yb}" font-weight="600" fill="{REF}">B · MOSS-TD-Edge_v2.litertlm: runs in Google\'s stock LiteRT-LM runtime and the AI Edge Gallery app, no custom code</text>')
    o.append(f'<text x="0" y="{yb + 15}" fill="{INK}">audio_encoder_hw: in-graph log-mel (DFT as conv1d) + encoder + in-graph time markers · embedder · prefill_decode (dynamic int8) · ≤ 30 s per call</text>')
    o.append("</svg>")
    return "".join(o)


# ------------------------------------------------------------------ data
def meetings():
    rows, src = {}, {}
    for line in open(os.path.join(D, "summary.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        rows[(r["set"], r["meeting"])] = r
        src[(r["set"], r["meeting"])] = D
    rp = os.path.join(D, "resume", "summary.jsonl")
    before = {}
    for line in open(rp, encoding="utf-8"):
        r = json.loads(line)
        k = (r["set"], r["meeting"])
        before[k] = rows[k]
        rows[k] = r
        src[k] = os.path.join(D, "resume")
    for k, r in rows.items():
        log = open(os.path.join(src[k], f"{k[0]}_{k[1]}.log"), encoding="utf-8").read()
        r["rtf"] = float(re.findall(r"rtf=([\d.]+)", log)[-1])
    for k, r in before.items():
        log = open(os.path.join(D, f"{k[0]}_{k[1]}.log"), encoding="utf-8").read()
        r["rtf"] = float(re.findall(r"rtf=([\d.]+)", log)[-1])
    return rows, before


def md_tables(md):
    """Ledger markdown -> HTML (headings, paragraphs, pipe tables, bullets). Inline `code` and **bold** only."""
    def inline(s):
        s = e(s)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", s)
    out, tbl, lst = [], [], False
    for line in md.splitlines() + [""]:
        if line.startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                tbl.append(cells)
            continue
        if tbl:
            out.append("<table class='ledger'><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in tbl[0]) +
                       "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>"
                                                        for r in tbl[1:]) + "</tbody></table>")
            tbl = []
        if line.startswith("- "):
            if not lst:
                out.append("<ul>")
                lst = True
            out.append(f"<li>{inline(line[2:])}</li>")
            continue
        if lst:
            out.append("</ul>")
            lst = False
        if line.startswith("## "):
            out.append(f"<h3>{inline(line[3:])}</h3>")
        elif line.startswith("# "):
            continue
        elif line.strip():
            out.append(f"<p class='small'>{inline(line)}</p>")
    return "\n".join(out)


def post_html():
    md = open(os.path.join(ROOT, "docs/linkedin_post.md"), encoding="utf-8").read()
    body = md.split("---", 1)[1].split("---", 1)[0].strip()
    paras = []
    for block in body.split("\n\n"):
        t = e(block.strip())
        t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t).replace("\n", "<br>")
        paras.append(f"<p>{t}</p>")
    return "\n".join(paras)


# ------------------------------------------------------------------ document
CSS = """
@page{size:A4;margin:16mm 16mm 18mm 16mm;@bottom-left{content:"MOSS-TD Edge · technical report";font:8pt 'IBM Plex Sans',Segoe UI,sans-serif;color:#5a6070}
@bottom-right{content:counter(page);font:8pt 'IBM Plex Sans',Segoe UI,sans-serif;color:#5a6070}}
@page:first{@bottom-left{content:none}@bottom-right{content:none}}
*{box-sizing:border-box}
svg{max-width:100%;height:auto}
body{margin:0;color:#10131a;font:9.6pt/1.5 'IBM Plex Sans','Segoe UI',sans-serif;-webkit-print-color-adjust:exact;print-color-adjust:exact}
h1{font-size:25pt;line-height:1.08;margin:0 0 8pt;font-weight:600;letter-spacing:-.01em}
h2{font-size:15pt;line-height:1.2;margin:0 0 6pt;font-weight:600;break-after:avoid}
h3{font-size:11pt;margin:12pt 0 4pt;font-weight:600;break-after:avoid}
h4{font-size:9.8pt;margin:8pt 0 2pt;font-weight:600;break-after:avoid}
p{margin:0 0 6pt}ul{margin:0 0 6pt;padding-left:14pt}li{margin:0 0 2pt}
.sec{break-before:page}.keep{break-inside:avoid}
.kicker{font-size:8.5pt;color:#c1121f;font-weight:600;margin-bottom:4pt}
.lede{font-size:11pt;color:#2a2f39;max-width:150mm}
.small{font-size:8.6pt}.mute{color:#5a6070}
code,.mono{font-family:'IBM Plex Mono',Consolas,monospace;font-size:8.4pt}
pre{font-family:'IBM Plex Mono',Consolas,monospace;font-size:7.9pt;background:#f3f4f7;padding:7pt 9pt;border-radius:3pt;white-space:pre-wrap;margin:0 0 7pt;break-inside:avoid}
table{border-collapse:collapse;width:100%;font-size:8.5pt;font-variant-numeric:tabular-nums;margin:0 0 8pt;break-inside:auto}
th,td{text-align:left;padding:3.5pt 6pt 3.5pt 0;border-bottom:.6pt solid #d9dce3;vertical-align:top}
th{font-weight:600;color:#5a6070;border-bottom:.9pt solid #10131a}
td.n,th.n{text-align:right;white-space:nowrap}tr.me td{font-weight:600}tr{break-inside:avoid}
.ledger{font-size:7.4pt}.ledger td,.ledger th{padding:2.5pt 5pt 2.5pt 0}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12pt}
.nums{display:grid;grid-template-columns:repeat(3,1fr);border-top:1pt solid #10131a;margin:12pt 0}
.num{padding:8pt 8pt 8pt 0;border-bottom:.6pt solid #d9dce3}
.num b{display:block;font-size:20pt;line-height:1;font-weight:600}.num span{display:block;font-size:8.2pt;color:#5a6070;margin-top:3pt}
.fig{margin:6pt 0 4pt;break-inside:avoid}.cap{font-size:8pt;color:#5a6070;margin:2pt 0 9pt}
.case{border-left:2pt solid #c1121f;padding:2pt 0 2pt 9pt;margin:0 0 10pt;break-inside:avoid}
.case .row{display:grid;grid-template-columns:20mm 1fr;gap:6pt;font-size:9pt;margin:1pt 0}
.case .row b{color:#5a6070;font-weight:600;font-size:8.2pt;text-transform:none}
.res{font-weight:600}
.post{border:.8pt solid #d9dce3;border-radius:4pt;padding:12pt 14pt;font-size:9.8pt;line-height:1.55;background:#fff}
.post p{margin:0 0 7pt}
.callout{background:#f3f4f7;border-radius:3pt;padding:7pt 9pt;margin:4pt 0 8pt;break-inside:avoid}
.toc td{border:0;padding:1.5pt 0}.toc td.n{color:#5a6070}
.cover-meta{font-size:8.6pt;color:#5a6070;margin-top:6pt}
"""


def build_html(toc=None):
    toc = toc or {k: "?" for k in ("s1", "s2", "s3", "s4", "s5", "A", "B", "C")}
    rows, before = meetings()
    order_zh = ["S_R004S01C01", "M_R003S01C01", "S_R003S01C01", "L_R003S01C02"]
    order_en = ["ES2004a", "IS1009a", "TS3003a", "EN2002a"]

    def mrow(k, tag=""):
        r = rows[k] if not tag else before[k]
        cp = r.get("cpCER", r.get("cpWER"))
        flat = r.get("CER_no_speakers", r.get("WER_no_speakers"))
        name = k[1] + (f" ({ {'S': 'small', 'M': 'medium', 'L': 'large'}[k[1][0]] })" if k[0] == "aishell4" else "") + tag
        return (f"<tr{' class=me' if k[1] == 'S_R004S01C01' else ''}><td>{e(name)}</td><td class=n>{r['minutes']:.1f}</td>"
                f"<td class=n>{r['ref_speakers']} / {r['hyp_speakers']}</td><td class=n>{pct(r['DER'])}</td>"
                f"<td class=n>{pct(r['missed'])}</td><td class=n>{pct(r['false_alarm'])}</td><td class=n>{pct(r['confusion'])}</td>"
                f"<td class=n>{pct(cp)}</td><td class=n>{pct(flat)}</td><td class=n>{r['rtf']:.2f}</td></tr>")

    mhead = ("<thead><tr><th>meeting</th><th class=n>min</th><th class=n>spk ref / found</th><th class=n>DER</th>"
             "<th class=n>missed</th><th class=n>FA</th><th class=n>confusion</th><th class=n>cp-err</th>"
             "<th class=n>err, no spk</th><th class=n>RTF</th></tr></thead>")
    zh_tbl = ("<table>" + mhead + "<tbody>" + "".join(mrow(("aishell4", m)) for m in order_zh) +
              mrow(("aishell4", "L_R003S01C02"), ", before resume") +
              "<tr class=me><td>pooled (shipped engine)</td><td class=n>153.5</td><td></td><td class=n>10.7%</td><td></td><td></td><td></td>"
              "<td class=n>26.3%</td><td class=n>14.3%</td><td class=n>0.59-0.80</td></tr></tbody></table>")
    en_tbl = ("<table>" + mhead + "<tbody>" + "".join(mrow(("ami", m)) for m in order_en) +
              mrow(("ami", "EN2002a"), ", before resume") +
              "<tr class=me><td>pooled (shipped engine)</td><td class=n>92.3</td><td></td><td class=n>22.8%</td><td></td><td></td><td></td>"
              "<td class=n>22.2%</td><td class=n>21.2%</td><td class=n>0.54-0.84</td></tr></tbody></table>")
    der_rows = [(f"{m} ({'zh' if s == 'aishell4' else 'en'})", (rows[(s, m)]["missed"], rows[(s, m)]["false_alarm"], rows[(s, m)]["confusion"]))
                for s, m in [("aishell4", x) for x in order_zh] + [("ami", x) for x in order_en]]
    ledger = open(os.path.join(ROOT, "benchmarks/results/ledger.md"), encoding="utf-8").read()

    H = []
    a = H.append
    # ---------------- cover
    a(f"""<section>
<div class=kicker>Inference engineering case study · Samsung Galaxy S23+ (Snapdragon 8 Gen 2) · December 2026</div>
<h1>Who said what, on a phone, offline: taking a 0.9B speech model from a workstation to a 2,048-token, 2.4 GB budget</h1>
<p class=lede>MOSS-TD Edge runs MOSS-Transcribe-Diarize (OpenMOSS, 0.9B) fully on device: transcript, speaker labels and
timestamps in one pass, CPU only. This report is the evidence trail. Each change was profiled before it was made and measured
after, with lossless checks where the change should not alter output. It also records what did not work.</p>
<div class=nums>
<div class=num><b>4.9%</b><span>Mandarin CER on FLEURS vs 15.0% for Gemma-4-E4B and 31.4% for Gemma-3n-E2B, same phone and runtime</span></div>
<div class=num><b>2.1×</b><span>decode speed-up from speculative decoding (8.8 → 18.6 tok/s), token-identical to greedy</span></div>
<div class=num><b>0.38</b><span>real-time factor, 90 s 3-speaker clip end to end: WAV in, speaker-labelled transcript out</span></div>
<div class=num><b>2.7×</b><span>faster audio encoder in Google's stock runtime after fixing a converter constant-fold (10.9 → 4.0 s)</span></div>
<div class=num><b>1.37 GB</b><span>peak memory with a file-backed weight cache (was 2.6-2.9 GB, phone has ~2.4 GB free)</span></div>
<div class=num><b>10.7%</b><span>DER on 2.5 h of far-field Mandarin meetings vs human labels (best meeting 5.5%)</span></div>
</div>
<div class=fig>{pipeline_svg()}</div>
<div class=cap>Figure 1. Two deployment targets for the same model. A: the C++ engine with the full feature set. B: a standard
<code>.litertlm</code> file for Google's stock runtime and AI Edge Gallery app (≤ 30 s per call).</div>
<table class=toc><tbody>
<tr><td>1. Problem and constraints</td><td class=n>{toc["s1"]}</td></tr>
<tr><td>2. Optimization log: six measured changes</td><td class=n>{toc["s2"]}</td></tr>
<tr><td>3. Accuracy: head-to-head and real meetings</td><td class=n>{toc["s3"]}</td></tr>
<tr><td>4. Negative results and limits</td><td class=n>{toc["s4"]}</td></tr>
<tr><td>5. Method and reproducibility · 6. Next steps</td><td class=n>{toc["s5"]}</td></tr>
<tr><td>Appendix A. LinkedIn post (final text)</td><td class=n>{toc["A"]}</td></tr>
<tr><td>Appendix B. Metrics ledger: every stage, before → after</td><td class=n>{toc["B"]}</td></tr>
<tr><td>Appendix C. Public results page (as printed)</td><td class=n>{toc["C"]}</td></tr>
</tbody></table>
</section>""")

    # ---------------- 1. problem
    a(f"""<section class=sec>
<h2>1. Problem and constraints</h2>
<p>The goal was meeting transcription that tells you <i>who</i> said what, with no network. That is a harder target
than ASR: the model emits a timestamp and a speaker tag for every turn, so a dense conversation produces many tokens per
second of audio, and the output must stay consistent across a 40-minute recording that never fits in one context.</p>
<div class=grid2><div>
<h4>Hardware budget (measured)</h4>
<table><tbody>
<tr><td>SoC</td><td>Snapdragon 8 Gen 2 (SM8550), 4 big-core threads (3 and 6 threads were slower)</td></tr>
<tr><td>Free RAM</td><td>~2.3-2.7 GB with normal apps open (7 GB device)</td></tr>
<tr><td>Thermals</td><td>throttles from the 3rd window of a sustained run: encoder 11 → 16.5 s/window</td></tr>
<tr><td>Decoder context</td><td>2,048 KV slots → one pass holds ~90 s of audio</td></tr>
</tbody></table>
</div><div>
<h4>Starting point</h4>
<p>A community LiteRT port (vieenrose) already matched PyTorch in f32 on a workstation. Rebuilding that would prove
nothing, so the work started where the port stopped: on-device bring-up, measurement, then speed, memory, long audio and
evaluation against human labels.</p>
<p>First on-phone run (host-prepared features, q8, greedy): <b>90 s clip in 55.8 s, RTF 0.62, 2.74 GB peak</b>,
all three speakers correct.</p>
</div></div>
<h3>Where the time went (90 s clip, first on-device run)</h3>
<div class=fig>{hbars([("decode (369 tokens, greedy)", 38.9, MINE), ("audio encoder (3 × 30 s chunks)", 9.9, GREY), ("prefill (1,246 tokens)", 7.0, GREY)], unit=" s", label_w=190)}</div>
<div class=cap>Figure 2. Decode was 70% of the run. In isolation, <code>prefill_128</code> costs 0.72 s, the price of about 5.8 decode steps
for 128 tokens. So each decode step pays a large fixed cost (weights plus the full KV cache), and pushing several tokens through one
pass is nearly free. That is exactly what speculative decoding exploits.</div>
<div class=callout><b>Engineering stance.</b> RTF &lt; 1 is throughput, not latency. RTF 0.62 still means waiting for a whole
90 s window before the first word, so the targets were per-step cost, time to first token and peak memory, not just RTF.</div>
</section>""")

    # ---------------- 2. optimization log
    def case(title, sym, diag, fix, res, ev):
        return (f"<div class=case><h4>{title}</h4><div class=row><b>Symptom</b><span>{sym}</span></div>"
                f"<div class=row><b>Diagnosis</b><span>{diag}</span></div><div class=row><b>Change</b><span>{fix}</span></div>"
                f"<div class=row><b>Result</b><span class=res>{res}</span></div><div class=row><b>Evidence</b><span class='mono small'>{ev}</span></div></div>")
    a(f"""<section>
<h2>2. Optimization log: six measured changes</h2>
<p class=mute>Each change follows the same format: what was observed, the measurement that explained it, the change, and the
before/after on the phone.</p>
{case("2.1 Speculative decoding on a phone (DFlash2), lossless",
      "Decode-bound: 8.8 tok/s, 70% of run time, large fixed cost per step.",
      "A drafter trained for this exact model exists (DFlash2: 5 layers reading the target's hidden states at layers 2/14/25, block of 8). "
      "A host prototype confirmed it is byte-identical to greedy. The 48k-vocab v1 drafter could not emit 4.6% of the Mandarin tokens, so DFlash2 (full vocab) was chosen.",
      "Re-exported the decoder with auxiliary hidden-state outputs and a <code>verify_8</code> signature, plus the embedder with <code>logits_8</code> "
      "(it reuses the tied embedding, avoiding a 155 MB duplicate head). Converted the drafter with its own context cache, ran the rank-256 selector in C++ "
      "over mmap'd fp16 codebooks, and wrote the accept loop in the engine.",
      "Decode 8.8 → 18.6 tok/s (q8), 8.7 → 19.4 (int4), tokens identical. 11 s English clip: 3.5×. 90 s clip RTF 0.67 → 0.45.",
      "docs/spec_decode_results.md")}
<div class=fig>{round_breakdown()}</div>
<div class=cap>Figure 3. Why it pays: one round costs 218 ms and yields 4.05 tokens on a hard, name-dense Mandarin clip (5.6-5.7 on 16-minute
meetings). The same tokens greedily cost about 506 ms. <code>verify_8</code> is now the floor at about 1.35× one greedy step for 8 rows.</div>
{case("2.2 The first drafter port made decoding slower",
      "Speculative decode took 77.7 s on the 90 s clip, slower than greedy. Each draft call took 680 ms in the engine (213 ms isolated).",
      "Op profile: 108 of 213 ms (51%) went to Copy, Transpose and Broadcast, ops that only move data. Attention repeat-interleaved the 2,048-slot cache from 8 to 16 heads and concatenated it with the block, in every layer.",
      "Head-major (pre-transposed) cache, the 2 query heads per KV head folded into rows (GQA folding), context and block scored separately, and only the scores concatenated.",
      "Draft call 213 → 23.6 ms (9×). Spec decode 77.7 → 19.8 s: a regression turned into a 2.1× speed-up.",
      "docs/decision_log.md D12")}
{case("2.3 Memory, not compute, was the wall",
      "q8 runs peaked at 2.6-2.9 GB. With ~2.4 GB free, zram thrashed (load average 25-36, low-memory-killer kills, USB drops) and spec decode took 272.8 s.",
      "XNNPACK repacks weights into anonymous memory, on top of the mmap'd model file.",
      "LiteRT CPU option <code>weight_cache_file_path</code>: packed weights live in a file-backed mmap the kernel can page out.",
      "Peak 2,588 → 1,365 MB (greedy) at the same speed; 1.71 GB with speculation.",
      "docs/decision_log.md D11")}
</section>""")
    a(f"""<section>
{case("2.4 Stock runtime: the encoder was dequantizing to float, and the converter quantized the front end",
      "In Google's LiteRT-LM runtime the v1 encoder took 10.9 s per 30 s window, so time to first token in Gallery was 13.8 s.",
      "Op profile: weight-only int8 is dequantized to F32 GEMM by XNNPACK (6.8 s). The erf polynomial left 26 EXP ops on the reference path, splitting the graph into 61 partitions. "
      "Dynamic int8 (fast qd8 kernels) had been rejected for accuracy (cosine 0.95-0.97). Root cause: a <code>n × 0.0</code> \"runtime zero\" was constant-folded, "
      "so the in-graph DFT kernel and mel filterbank became int8 constants, and the converter was quantizing the signal processing, not the transformer.",
      "GELU rebuilt from delegable ops (exp(−y) = 1/sigmoid(y) − 1, still exact to 4.6e-7), and <code>relu(−n)</code>, which the converter cannot fold, so the front end stays float.",
      "Partitions 61 → 9. Dynamic int8 cosine 0.998-0.999. Encoder 10.9 → 3.9-4.1 s. End to end in the stock runtime: 30 s Mandarin 22.2 → 9.1 s (RTF 0.30), 11 s English 19.0 → 8.0 s, same transcripts, peak 2.08 → 1.57 GB.",
      "docs/litertlm_design.md · conversion/litertlm/")}
<div class=fig>{before_after([("encoder, 30 s window", 10.9, 4.0, " s", "lower"), ("30 s zh clip, wall", 22.2, 9.1, " s", "lower"), ("11 s en clip, wall", 19.0, 8.0, " s", "lower"), ("peak RSS (en clip)", 2.08, 1.57, " GB", "lower")])}</div>
<div class=cap>Figure 4. v1 → v2 <code>.litertlm</code> in the unmodified LiteRT-LM Android runtime (grey: before, red: after).</div>
{case("2.5 Shipping into an app I don't control: AI Edge Gallery",
      "The file loaded in the LiteRT-LM C API but failed in Gallery 1.0.23: <code>Failed to open tflite_weights:tf_lite_embedder</code>.",
      "Builder 0.20 deduplicates the tied embedding into a shared <code>TFLiteWeights</code> section, which needs runtime ≥ 0.19; Gallery ships 0.18.1.",
      "Keep weights inside each model section (<code>--weights-in-model-graph</code>, no dedupe): 944 → 1,100 MB.",
      "Runs in the stock Play Store Gallery (Audio Scribe). v2 on a 26 s, five-speaker meeting cut: all speakers separated, "
      "time to first token 13.8 → 8.1 s (v1 → v2), RAM 3.25 → 1.69 GB.",
      "benchmarks/results/s23/litertlm/gallery/")}
{case("2.6 Long meetings: windowing, speaker linking, and the context-limit bug the benchmark found",
      "One pass holds ~90 s. On human-labelled meetings, 117 s of one 36-min meeting (5.5%) was never transcribed.",
      "Every early stop ended exactly where prompt + output reached about 2,040 of the 2,048 KV slots (1233+807, 1142+898, 1192+848). Fast "
      "back-and-forth produces many timestamp and speaker tokens per second, the output had no EOS, and it ended mid-token.",
      "Pause-cut windows, units = (window, local speaker), WeSpeaker embeddings with constrained agglomerative linking. "
      "<b>Resume:</b> if a window's output lacks EOS, keep its closed segments and start the next window at the last closed timestamp. "
      "This adds no extra pass, and a minimum 10 s advance prevents loops.",
      "EN2002a: untranscribed 117 → 0 s, DER 32.4 → 28.2%, cpWER 29.5 → 25.8%, +4% run time. Pooled AMI DER 24.8 → 22.8%.",
      "benchmarks/results/s23/diar/resume/ · runtime/engine/moss_td_engine.cc")}
</section>""")

    # ---------------- 3. accuracy
    a(f"""<section>
<h2>3. Accuracy: head-to-head and real meetings</h2>
<h3>3.1 Against the audio models Google ships in its own app</h3>
<p>Same phone, same stock LiteRT-LM runtime (v0.19.1 C API, CPU), 100 FLEURS clips per language, the same normalizer
(numerals, glosses, Whisper English normalizer, t2s). MOSS-TD also emits speakers and timestamps; the Gemma models only transcribe.</p>
<div class=grid2><div class=fig>{hbars([("MOSS-TD Edge v2", 4.9, MINE), ("Gemma-4-E4B-it", 15.0, GREY), ("Gemma-3n-E2B-it", 31.4, GREY)], unit="%", label_w=110, width=300, maxv=36)}
<div class=cap>Mandarin CER (lower is better)</div></div>
<div class=fig>{hbars([("MOSS-TD Edge v2", 7.2, MINE), ("Gemma-4-E4B-it", 10.0, GREY), ("Gemma-3n-E2B-it", 10.1, GREY)], unit="%", label_w=110, width=300, maxv=36)}
<div class=cap>English WER (lower is better)</div></div></div>
<table><thead><tr><th>system</th><th class=n>zh CER (median clip)</th><th class=n>en WER (median clip)</th><th class=n>s / clip zh / en</th><th class=n>peak RAM</th><th class=n>file</th></tr></thead><tbody>
<tr class=me><td>MOSS-TD Edge v2</td><td class=n>4.9% (2.0%)</td><td class=n>7.2% (4.2%)</td><td class=n>9.7 / 10.1</td><td class=n>1.46 GB</td><td class=n>1.1 GB</td></tr>
<tr><td>Gemma-4-E4B-it</td><td class=n>15.0% (10.3%)</td><td class=n>10.0% (7.3%)</td><td class=n>9.3 / 8.6</td><td class=n>2.8-2.9 GB</td><td class=n>3.7 GB</td></tr>
<tr><td>Gemma-3n-E2B-it</td><td class=n>31.4% (15.7%)</td><td class=n>10.1% (7.4%)</td><td class=n>9.1 / 8.5</td><td class=n>2.9 GB</td><td class=n>3.7 GB</td></tr>
</tbody></table>
<p class=small>Caveats: Gemma ran with its shipped default sampler (the C API's greedy/top-k overrides are unimplemented on CPU). MOSS-TD is
5-18% slower per clip because it also writes timestamps and speaker tags. One FLEURS English reference is truncated; all three models
produced the same extra sentence beyond it.</p>
<h4>Inside the Gallery app itself</h4>
<p>Same Audio Scribe task, same 26.3 s clip (AISHELL-4 S_R004S01C01, 0:04-0:30: five people introduce themselves, then the
manager speaks), each model as Gallery runs it by default. The phone was in normal use, with other apps open.</p>
<table><thead><tr><th>model in Gallery</th><th>accelerator</th><th class=n>load</th><th class=n>first token</th><th class=n>decode</th><th class=n>RAM</th><th>result</th></tr></thead><tbody>
<tr class=me><td>MOSS-TD Edge v2 (imported)</td><td>CPU</td><td class=n>2.9 s</td><td class=n>8.1 s</td><td class=n>21.5 tok/s</td><td class=n>1.69 GB</td><td>transcript, 5/5 speakers, timestamps</td></tr>
<tr><td>Gemma-4-E4B-it</td><td>GPU</td><td class=n>22-31 s</td><td class=n>12.1 s</td><td class=n>5.8 tok/s</td><td class=n>4.06 GB</td><td>app killed by Android for low memory, twice</td></tr>
</tbody></table>
<p class=small>Android's exit record for both Gemma runs is <code>LOW_MEMORY</code> with the app in the foreground: once right after
loading, once after answering. That Gemma run had no text prompt, so its output is not used for accuracy; the FLEURS table above is the
accuracy comparison. Recordings and logs: <code>benchmarks/results/s23/litertlm/gallery/</code>.</p>
<h3>3.2 Whole meetings against human labels</h3>
<p>Eight public meetings, 4 h of audio, one settings file for everything. Each meeting is one engine run on the phone,
cooled below 42 °C first. DER: pyannote.metrics, ±0.25 s collar, overlap scored. cp-err: each speaker's words joined, speakers matched
by minimum edits (cpWER for English, cpCER for Mandarin).</p>
<div class=fig>{lanes_svg()}</div>
<div class=cap>Figure 5. AISHELL-4 S_R004S01C01, 5:30-8:30, single far-field channel. Blue: human annotation. Red: the phone's output on the
same speaker's lane. Whole meeting: DER 5.5%, all 5 speakers found in 39 minutes.</div>
<div class=keep><h4>AISHELL-4: Mandarin, far-field, single channel (154 min)</h4>
{zh_tbl}</div>
</section>""")
    a(f"""<section>
<div class=keep><h4>AMI: English, headset mix (92 min)</h4>
{en_tbl}</div>
<h3>3.3 Error anatomy: where the DER comes from</h3>
<div class=fig>{stacked(der_rows)}</div>
<div class=cap>Figure 6. DER split per meeting (shipped engine). Missed speech dominates in English; confusion dominates in the
Mandarin large room.</div>
<div class=grid2><div>
<h4>Missed speech (English)</h4>
<ul class=small>
<li><b>Tight segment edges.</b> TS3003a: 267 uncovered pieces, only 3 s of them in gaps ≥ 3 s. No words are lost: it has the best WER (12.5%).</li>
<li><b>Overlap.</b> The model writes one speaker at a time. EN2002a is 27% overlapped speech.</li>
<li><b>Context-limit truncation.</b> Fixed (section 2.6).</li>
</ul></div><div>
<h4>Speaker confusion (Mandarin large room)</h4>
<p class=small>An oracle that gives each (window, local speaker) unit its true speaker isolates the stage that causes the confusion:</p>
<table><thead><tr><th>meeting</th><th class=n>engine (pre-resume units)</th><th class=n>oracle linking</th></tr></thead><tbody>
<tr><td>L_R003S01C02 (large)</td><td class=n>10.1%</td><td class=n>2.6%</td></tr>
<tr><td>S_R003S01C01</td><td class=n>6.3%</td><td class=n>0.5%</td></tr>
<tr><td>EN2002a</td><td class=n>1.0%</td><td class=n>0.8%</td></tr></tbody></table>
<p class=small>The model's speaker tags within a window are right; cross-window linking is what fails, and it is limited by
the embedding. Same-speaker unit cosine averages 0.51 against 0.27 for different speakers, with wide overlap.</p>
</div></div>
</section>""")

    # ---------------- 4. negative results
    a(f"""<section>
<h2 style="margin-top:8pt">4. Negative results and limits</h2>
<p class=mute>Recorded because they cost time and constrain the next step.</p>
<h4>Speaker-linking retune: no change shipped</h4>
<p>The engine's clustering is ported to Python (<code>relink.py</code>, which reproduces the engine output exactly) and replayed on the
dumped unit embeddings. 30+ settings were tried on all 8 meetings: thresholds 0.40-0.60, small-cluster folding by duration or share,
clustering long units first and then assigning short ones with centroid refinement. The best large-room setting (19.1 → 18.0%) took the
best meeting from 5.5% to 9.4%. The linker was kept. The resume fix also showed this instability: on the large room it recovered 35 s of
audio and improved CER (22.4 → 21.6%), but the shifted windows changed the units, and confusion went from 10.1% to 12.0%.</p>
<h4>GPU and NPU</h4>
<ul>
<li><b>GPU (Adreno 740).</b> The TFLite GPU delegate rejects parts of the encoder graph (rank-0 tensors, ABS v5, broadcast ADD,
comparisons, CAST, GATHER_ND). Rank-0 was fixed by exporting rank-1 tensors. But LiteRT-LM's GPU backend runs only <code>prefill_decode</code>
and keeps the audio encoder on CPU, so it would not have moved time to first token. Not pursued.</li>
<li><b>NPU (Hexagon).</b> Not attempted. It needs a fully static int8/int16 graph, compiled ahead of time for SM8550, plus Qualcomm dispatch
libraries. This is the highest-value next step for time to first token (section 6).</li>
</ul>
<h4>Other limits, stated</h4>
<ul>
<li>One phone model. Thermal state is controlled (cool-down gate) but not identical across runs; RTF varies 0.54-0.84 with meeting length.</li>
<li>The stock-runtime file handles ≤ 30 s per call: the runtime cannot give the model absolute time markers across windows. Long meetings need the C++ engine.</li>
<li>Overlapped speech is written for one speaker at a time, which is a model property, not an engine bug.</li>
<li>Meeting rows other than EN2002a and L_R003S01C02 come from the engine before the resume fix. They had 0-2 early stops (≤ 12 s each) and were not rerun.</li>
</ul>
<h3>Earlier competitor check</h3>
<p>VibeVoice-ASR-Streaming-1.5B (a LiteRT-LM speaker-attributed ASR model) on the same phone and 90 s Mandarin clip: RTF 0.53 on CPU
and streaming, but it labelled every speaker <code>Speaker 0</code> and garbled domain terms. That was one clip, so no CER is claimed;
it motivated the human-labelled evaluation above.</p>
</section>""")

    # ---------------- 5/6
    a(f"""<section>
<h2>5. Method and reproducibility</h2>
<ul>
<li><b>Lossless checks.</b> Speculative decoding is verified token-identical to greedy on every reported clip, host and phone. Converted graphs
are verified against the PyTorch reference by feature cosine and exhaustive layout checks (all 375 audio lengths for the in-graph time markers).</li>
<li><b>Benchmark hygiene.</b> Clean reboot, a settle gate before every run (SoC &lt; 42-45 °C, load average &lt; 3), runs detached with
<code>setsid nohup</code> so USB drops cannot kill them, 4 threads, every phase timed in the engine.</li>
<li><b>Metrics.</b> CER/WER after a fixed normalizer, with clip medians and runaway counts alongside means. DER from pyannote.metrics with
explicit collar and UEM. cpWER/cpCER with Hungarian speaker assignment. Missed speech split into edges, overlap and truncation by
<code>diar_analyze.py</code>.</li>
<li><b>Ledger.</b> Every stage has a before/after row with the command and the raw log (Appendix B).</li>
</ul>
<pre>python benchmarks/eval/fleurs_prep.py ...                      # FLEURS subsets (CC BY 4.0)
sh benchmarks/phone_asr_matrix.sh                             # head-to-head on the phone
python benchmarks/eval/score_asr.py --json-out summary.jsonl  # CER/WER
python benchmarks/eval/diar_prep.py aishell4 S_R004S01C01     # meetings + human references
sh benchmarks/phone_diar.sh aishell4_S_R004S01C01             # whole-meeting run on the phone
python benchmarks/eval/score_diar.py --set aishell4 --meeting S_R004S01C01 hyp.txt
python benchmarks/eval/relink.py --sweep                      # offline speaker-linking replay</pre>
<div class=keep><h2 style="margin-top:4pt">6. Next steps, by expected impact</h2>
<table><thead><tr><th>step</th><th>why</th><th>expected effect</th></tr></thead><tbody>
<tr><td>Audio encoder on the Hexagon NPU</td><td>Encoder is the fixed cost behind time to first token (one 30 s chunk always runs)</td><td>Time to first token from seconds toward sub-second; frees the CPU for decode</td></tr>
<tr><td>Better speaker embedding for far-field audio</td><td>Oracle linking shows large-room confusion 10-12% → 2.6% is available</td><td>Lower DER in reverberant rooms</td></tr>
<tr><td>Shorter windows with carried context</td><td>Live captions need small windows to be cheap; speculation makes decode cheap</td><td>Streaming output instead of 80-90 s batches</td></tr>
<tr><td>Overlap-aware output</td><td>Overlap is most of the remaining English DER</td><td>Needs model-side work; out of scope for the runtime</td></tr>
</tbody></table>
</div>
<h3 style="margin-top:6pt">Credits</h3>
<p class=small>Model: MOSS-Transcribe-Diarize, OpenMOSS (Apache-2.0). LiteRT port this builds on: vieenrose moss-td-port. Drafter: DFlash2 by
wilsonzheng0327, served in sglang-omni. Runtime: Google LiteRT and LiteRT-LM. Speaker embedding: WeSpeaker ResNet34. Data: FLEURS (CC BY 4.0),
AMI (CC BY 4.0), AISHELL-4 (CC BY-SA 4.0). Gemma models were used only as benchmark comparisons.</p>
</section>""")

    # ---------------- appendices
    a(f"""<section class=sec>
<div class=kicker>Appendix A</div>
<h2>LinkedIn post (final text)</h2>
<p class=mute small>Repository and results: github.com/chiatzenw-cur/moss-td-edge.</p>
<div class=post>{post_html()}</div>
</section>""")
    a(f"""<section class=sec>
<div class=kicker>Appendix B</div>
<h2>Metrics ledger: every stage, before → after</h2>
{md_tables(ledger)}
</section>""")
    return ("<!DOCTYPE html><html lang=en><head><meta charset=utf-8><title>MOSS-TD Edge: technical report</title>"
            "<link href='https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400&family=IBM+Plex+Sans:ital,wght@0,400;0,600;1,400&family=Noto+Sans+SC&display=swap' rel=stylesheet>"
            f"<style>{CSS}</style></head><body>" + "\n".join(H) + "</body></html>")


def edge():
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              shutil.which("chrome") or "", shutil.which("google-chrome") or ""):
        if p and os.path.exists(p):
            return p
    sys.exit("no Edge/Chrome found")


def to_pdf(src, dst):
    subprocess.run([edge(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=15000",
                    f"--print-to-pdf={dst}", "file:///" + src.replace("\\", "/")], check=True, capture_output=True)


HEADS = (("s1", "1. Problem and constraints"), ("s2", "2. Optimization log"), ("s3", "3. Accuracy: head-to-head"),
         ("s4", "4. Negative results and limits"), ("s5", "5. Method and reproducibility"),
         ("A", "LinkedIn post (final text)"), ("B", "Metrics ledger: every stage"))
TITLES = {"s1": "1. Problem and constraints", "s2": "2. Optimization log", "s3": "3. Accuracy", "s4": "4. Negative results and limits",
          "s5": "5. Method, reproducibility, next steps", "A": "Appendix A. LinkedIn post", "B": "Appendix B. Metrics ledger",
          "C": "Appendix C. Results page"}


def find_pages(pdf):
    """0-based page index of each section heading in the rendered report (first page whose text contains it)."""
    from pypdf import PdfReader
    texts = [" ".join((pg.extract_text() or "").split()) for pg in PdfReader(pdf).pages]
    out = {}
    for key, head in HEADS:
        hits = [i for i, t in enumerate(texts) if i > 0 and head in t]
        if not hits:
            sys.exit(f"heading not found in PDF: {head}")
        out[key] = hits[0]
    return out


def main():
    from pypdf import PdfReader, PdfWriter
    out_dir = HERE
    rep_html = os.path.join(out_dir, "report.html")
    tmp1, tmp2 = os.path.join(out_dir, "_report.pdf"), os.path.join(out_dir, "_page.pdf")
    # pass 1 lays out with "?" page numbers; pass 2 fills the TOC from where the headings actually landed
    open(rep_html, "w", encoding="utf-8").write(build_html())
    to_pdf(rep_html, tmp1)
    pages = find_pages(tmp1)
    pages["C"] = len(PdfReader(tmp1).pages)  # the results page follows the report
    open(rep_html, "w", encoding="utf-8").write(build_html({k: str(v + 1) for k, v in pages.items()}))
    to_pdf(rep_html, tmp1)
    assert {**find_pages(tmp1), "C": len(PdfReader(tmp1).pages)} == pages, "TOC numbers changed the layout"
    to_pdf(os.path.join(ROOT, "demo/results_page/index.html"), tmp2)
    w = PdfWriter()
    r1 = PdfReader(tmp1)
    for p in r1.pages:
        w.add_page(p)
    n1 = len(r1.pages)
    for p in PdfReader(tmp2).pages:
        w.add_page(p)
    w.add_outline_item("Cover and summary", 0)
    for key in TITLES:
        w.add_outline_item(TITLES[key], pages[key])
    w.add_metadata({"/Title": "MOSS-TD Edge: offline speaker-attributed transcription on a phone (technical report)",
                    "/Subject": "Inference engineering case study"})
    dst = os.path.join(out_dir, "MOSS-TD-Edge_report.pdf")
    with open(dst, "wb") as f:
        w.write(f)
    os.remove(tmp1)
    os.remove(tmp2)
    print("wrote", dst, "pages:", n1, "+", len(w.pages) - n1, "sections:", {k: v + 1 for k, v in pages.items()})


if __name__ == "__main__":
    main()
