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


def main():
    os.makedirs(OUT, exist_ok=True)
    figs = {
        "speaker_lanes.svg": br.lanes_svg(),
        "head_to_head_zh.svg": br.hbars([("MOSS-TD Edge v2", 4.9, br.MINE), ("Gemma-4-E4B-it", 15.0, br.GREY),
                                         ("Gemma-3n-E2B-it", 31.4, br.GREY)], unit="%", label_w=110, width=320, maxv=36),
        "head_to_head_en.svg": br.hbars([("MOSS-TD Edge v2", 7.2, br.MINE), ("Gemma-4-E4B-it", 10.0, br.GREY),
                                         ("Gemma-3n-E2B-it", 10.1, br.GREY)], unit="%", label_w=110, width=320, maxv=36),
    }
    for name, svg in figs.items():
        open(os.path.join(OUT, name), "w", encoding="utf-8").write(standalone(svg))
        print("wrote", name)


if __name__ == "__main__":
    main()
