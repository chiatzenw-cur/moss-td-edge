"""Write the README figures (SVG) from the same drawing code as the report: python docs/report/make_readme_figures.py"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
import build_report as br  # noqa: E402

OUT = os.path.join(br.ROOT, "docs/media")


def standalone(svg, pad=12):
    """Give a report SVG a white card background, padding and an explicit font so it renders the same on GitHub."""
    m = re.match(r'<svg viewBox="0 0 ([\d.]+) ([\d.]+)"[^>]*>', svg)
    w, h = float(m.group(1)), float(m.group(2))
    body = svg[m.end():-len("</svg>")]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-pad} {-pad} {w + 2 * pad} {h + 2 * pad}" '
            f'width="{(w + 2 * pad) * 1.4:.0f}" font-family="Segoe UI, Helvetica, Arial, sans-serif" font-size="10">'
            f'<rect x="{-pad}" y="{-pad}" width="{w + 2 * pad}" height="{h + 2 * pad}" rx="6" fill="#ffffff"/>{body}</svg>')


E = br.e
INK, MUTE, RULE, MINE, GREY, REF = br.INK, br.MUTE, br.RULE, br.MINE, br.GREY, br.REF


def title(o, x, y, text, sub=None):
    o.append(f'<text x="{x}" y="{y}" font-size="12" font-weight="700" fill="{INK}">{E(text)}</text>')
    if sub:
        o.append(f'<text x="{x}" y="{y + 14}" fill="{MUTE}">{E(sub)}</text>')


def draft_ops():
    """Op profile of the draft's propose call, before vs after the attention rewrite (benchmarks/results/s23/profiles)."""
    rows = [("Copy", 50.824, 4.497), ("Transpose", 38.700, 0.060), ("Batch matmul (F32)", 31.576, 8.477),
            ("Elementwise", 31.021, 0.744), ("BROADCAST_TO", 18.342, 0.003), ("Int8 GEMM (weights)", 13.035, 3.757),
            ("Dynamic update slice", 8.391, 4.683)]
    W, lw, top, bh, gap = 560, 130, 40, 9, 9
    sc = (W - lw - 70) / 55
    h = top + len(rows) * (2 * bh + gap) + 30
    o = [f'<svg viewBox="0 0 {W} {h}" width="{W}" xmlns="http://www.w3.org/2000/svg" font-size="10">']
    title(o, 0, 12, "Draft propose call, time by op type (ms)",
          "First export 212.7 ms per call, after the rewrite 23.6 ms. S23+, TFLite benchmark_model op profiling.")
    for i, (lab, b, a) in enumerate(rows):
        y = top + i * (2 * bh + gap)
        o.append(f'<text x="{lw - 8}" y="{y + bh + 4}" text-anchor="end" fill="{INK}">{E(lab)}</text>')
        for k, (v, col, fw) in enumerate(((b, GREY, 400), (a, MINE, 600))):
            w = max(1.2, v * sc)
            yy = y + k * bh
            o.append(f'<rect x="{lw}" y="{yy}" width="{w:.1f}" height="{bh - 1}" rx="1" fill="{col}"/>')
            lab_v = f"{v:.1f}" if v >= 1 else (f"{v:.2f}" if v >= 0.01 else f"{v:.3f}")
            o.append(f'<text x="{lw + w + 4:.1f}" y="{yy + bh - 2}" fill="{INK}" font-weight="{fw}">{lab_v}</text>')
    ly = h - 10
    o.append(f'<rect x="{lw}" y="{ly - 8}" width="10" height="8" fill="{GREY}"/><text x="{lw + 14}" y="{ly}" fill="{MUTE}">first export</text>'
             f'<rect x="{lw + 95}" y="{ly - 8}" width="10" height="8" fill="{MINE}"/><text x="{lw + 109}" y="{ly}" fill="{MUTE}">head-major cache + GQA folding</text>')
    o.append("</svg>")
    return "".join(o)


def encoder_ops():
    """Audio encoder in the .litertlm, one 30 s window: v1, GELU fix only, v2 (benchmarks/results/s23/profiles/encoder_*.log)."""
    parts = [("float32 GEMM (int8 weights unpacked)", "#7d8594"), ("int8 GEMM", MINE), ("attention matmul", REF),
             ("elementwise", "#8fb3d9"), ("EXP / SIGN, not delegated", "#e8a33d"), ("softmax + other", "#d4d7de")]
    rows = [("v1: weight-only int8", [8059.7, 0, 1838.2, 1001.6, 563.2, 12194.1 - 8059.7 - 1838.2 - 1001.6 - 563.2],
             "61 partitions · 2.94 GB at load"),
            ("GELU rebuilt", [7599.2, 0, 1884.2, 817.3 + 118.4, 0, 11000 - 7599.2 - 1884.2 - 817.3 - 118.4],
             "9 partitions · 2.89 GB"),
            ("v2: float front end, int8 GEMM", [0, 1219.1, 1824.6, 815.4 + 119.0, 0, 4597.1 - 1219.1 - 1824.6 - 815.4 - 119.0],
             "11 partitions · 0.81 GB")]
    W, lw, top, bh, gap = 640, 170, 40, 18, 16
    sc = (W - lw - 200) / 12500
    h = top + len(rows) * (bh + gap) + 44
    o = [f'<svg viewBox="0 0 {W} {h}" width="{W}" xmlns="http://www.w3.org/2000/svg" font-size="10">']
    title(o, 0, 12, "Audio encoder, one 30 s window, time by op type",
          "S23+, 4 threads, op profiling on (adds ~10%). Without profiling: 10.9 s → 4.0 s.")
    for i, (lab, vals, note) in enumerate(rows):
        y = top + i * (bh + gap)
        o.append(f'<text x="{lw - 8}" y="{y + 13}" text-anchor="end" fill="{INK}">{E(lab)}</text>')
        x = lw
        for v, (_, col) in zip(vals, parts):
            w = v * sc
            if w > 0:
                o.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bh}" fill="{col}"/>')
            x += w
        o.append(f'<text x="{x + 5:.1f}" y="{y + 13}" font-weight="600" fill="{INK}">{sum(vals) / 1000:.1f} s</text>'
                 f'<text x="{x + 42:.1f}" y="{y + 13}" fill="{MUTE}">{E(note)}</text>')
    lx, ly = lw, top + len(rows) * (bh + gap) + 6
    for name, col in parts:
        wlab = 6 * len(name) + 26
        if lx + wlab > W:
            lx, ly = lw, ly + 15
        o.append(f'<rect x="{lx}" y="{ly - 8}" width="10" height="8" fill="{col}"/><text x="{lx + 14}" y="{ly}" fill="{MUTE}">{E(name)}</text>')
        lx += wlab
    o.append("</svg>")
    return "".join(o)


def memory_wall():
    """Peak RSS vs the RAM free on the phone with apps open (decision log D11, ledger)."""
    rows = [("q8 engine, packed weights in RAM", 2588, GREY, "zram thrash: speculative decode took 272.8 s"),
            ("+ file-backed weight cache", 1365, MINE, "speculative decode 19.8 s, same tokens")]
    W, lw, top, bh, gap = 600, 180, 40, 18, 26
    sc = (W - lw - 70) / 3000
    h = top + len(rows) * (bh + gap) + 6
    o = [f'<svg viewBox="0 0 {W} {h}" width="{W}" xmlns="http://www.w3.org/2000/svg" font-size="10">']
    title(o, 0, 12, "Peak memory vs what the phone has free",
          "S23+ (8 GB) with apps open has ~2.3–2.7 GB available. 90 s, 3-speaker clip.")
    x0, x1 = lw + 2300 * sc, lw + 2700 * sc
    for i, (lab, v, col, note) in enumerate(rows):
        y = top + i * (bh + gap)
        w = v * sc
        o.append(f'<text x="{lw - 8}" y="{y + 13}" text-anchor="end" fill="{INK}">{E(lab)}</text>'
                 f'<rect x="{lw}" y="{y}" width="{w:.1f}" height="{bh}" rx="1.5" fill="{col}"/>'
                 f'<text x="{lw + w + 5:.1f}" y="{y + 13}" font-weight="600" fill="{INK}">{v / 1000:.2f} GB</text>'
                 f'<text x="{lw}" y="{y + bh + 12}" fill="{MUTE}">{E(note)}</text>')
    yb = top + len(rows) * (bh + gap) - gap + 2
    o.append(f'<rect x="{x0:.1f}" y="{top - 4}" width="{x1 - x0:.1f}" height="{yb - top + 4}" fill="#e8a33d" opacity="0.22"/>'
             f'<line x1="{x0:.1f}" x2="{x0:.1f}" y1="{top - 4}" y2="{yb}" stroke="#e8a33d" stroke-dasharray="3 2"/>'
             f'<text x="{x0 - 4:.1f}" y="{top - 8}" text-anchor="end" fill="#a8661a">free RAM 2.3–2.7 GB</text>')
    o.append("</svg>")
    return "".join(o)


def titled(svg, text, sub):
    """Put a title above an existing chart SVG."""
    import re as _re
    m = _re.match(r'<svg viewBox="0 0 ([\d.]+) ([\d.]+)"[^>]*>', svg)
    w, h = float(m.group(1)), float(m.group(2))
    o = [f'<svg viewBox="0 0 {w} {h + 36}" width="{w}" xmlns="http://www.w3.org/2000/svg" font-size="10">']
    title(o, 0, 12, text, sub)
    o.append(f'<g transform="translate(0,36)">{svg[m.end():-len("</svg>")]}</g></svg>')
    return "".join(o)


def time_budget():
    """Where a 90 s clip's time went before speculation (decision log D7)."""
    parts = [("audio encoder", 9.9, REF), ("prefill", 7.0, "#8fb3d9"), ("decode, one token per step", 38.9, MINE)]
    W, lw = 600, 0
    sc = (W - 60) / 56
    o = [f'<svg viewBox="0 0 {W} 92" width="{W}" xmlns="http://www.w3.org/2000/svg" font-size="10">']
    title(o, 0, 12, "90 s, 3-speaker clip, greedy decoding: 55.8 s",
          "Decode is 70%. Prefilling 128 tokens cost 0.72 s, the price of 5.8 decode steps, so each step pays a fixed cost.")
    x, y = lw, 34
    for name, v, col in parts:
        w = v * sc
        o.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="22" fill="{col}"/>'
                 f'<text x="{x + 5:.1f}" y="{y + 15}" fill="#ffffff" font-weight="600">{v:g} s</text>'
                 f'<text x="{x:.1f}" y="{y + 36}" fill="{MUTE}">{E(name)}</text>')
        x += w
    o.append(f'<text x="0" y="86" fill="{INK}">→ verify 8 drafted tokens in one pass for about the price of one step (speculative decoding).</text>')
    o.append("</svg>")
    return "".join(o)


def main():
    os.makedirs(OUT, exist_ok=True)
    figs = {
        "speaker_lanes.svg": br.lanes_svg(),
        "head_to_head_zh.svg": br.hbars([("MOSS-TD Edge v2", 4.9, br.MINE), ("Gemma-4-E4B-it", 15.0, br.GREY),
                                         ("Gemma-3n-E2B-it", 31.4, br.GREY)], unit="%", label_w=110, width=320, maxv=36),
        "head_to_head_en.svg": br.hbars([("MOSS-TD Edge v2", 7.2, br.MINE), ("Gemma-4-E4B-it", 10.0, br.GREY),
                                         ("Gemma-3n-E2B-it", 10.1, br.GREY)], unit="%", label_w=110, width=320, maxv=36),
        "diag_time_budget.svg": time_budget(),
        "diag_spec_round.svg": titled(br.round_breakdown(), "One speculative round vs the greedy steps it replaces",
                                      "q8, 90 s Mandarin clip: 4.05 tokens accepted per round on average, output token-identical."),
        "diag_draft_ops.svg": draft_ops(),
        "diag_memory.svg": memory_wall(),
        "diag_encoder_ops.svg": encoder_ops(),
    }
    for name, svg in figs.items():
        open(os.path.join(OUT, name), "w", encoding="utf-8").write(standalone(svg))
        print("wrote", name)


if __name__ == "__main__":
    main()
