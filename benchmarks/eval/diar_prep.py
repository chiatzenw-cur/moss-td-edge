"""Human-labeled meeting references for speaker-attributed evaluation.

python benchmarks/eval/diar_prep.py ami ES2004a IS1009a TS3003a EN2002a
python benchmarks/eval/diar_prep.py aishell4 <meeting ids...>  (default: first 4 test meetings)

Writes data/diar/<set>/<meeting>/: audio.wav (16 kHz mono int16), ref.rttm, ref.uem, ref_text.json {speaker: text}.

AMI (CC BY 4.0): Mix-Headset audio, RTTM + UEM from pyannote/AMI-diarization-setup ("only_words", the standard
setup), per-speaker words from the AMI manual annotations 1.6.2 (words/<m>.<X>.words.xml, <w> tokens in time order).
AISHELL-4 (CC BY-SA 4.0): test/wav/<m>.flac channel 0 (far-field), test/TextGrid/<m>.TextGrid (one tier per speaker).
"""
import json
import os
import re
import sys
import tarfile
import zipfile
import xml.etree.ElementTree as ET

import numpy as np
import soundfile as sf

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def write_wav(path, x, sr):
    if x.ndim > 1:
        x = x[:, 0]
    if sr != 16000:
        from scipy.signal import resample_poly
        g = np.gcd(sr, 16000)
        x = resample_poly(x, 16000 // g, sr // g)
    sf.write(path, np.clip(x, -1, 1), 16000, subtype="PCM_16")
    return len(x) / 16000


def prep_ami(meetings):
    src = os.path.join(ROOT, "data/ami")
    z = zipfile.ZipFile(os.path.join(src, "ami_public_manual_1.6.2.zip"))
    for m in meetings:
        out = os.path.join(ROOT, "data/diar/ami", m)
        os.makedirs(out, exist_ok=True)
        x, sr = sf.read(os.path.join(src, f"{m}.Mix-Headset.wav"), dtype="float32")
        dur = write_wav(os.path.join(out, "audio.wav"), x, sr)
        for ext in ("rttm", "uem"):
            with open(os.path.join(src, f"{m}.{ext}")) as f, open(os.path.join(out, f"ref.{ext}"), "w") as g:
                g.write(f.read())
        texts, timed = {}, []
        for name in sorted(n for n in z.namelist() if re.fullmatch(rf"words/{m}\.[A-Z]\.words\.xml", n)):
            spk = name.split(".")[1]
            words = []
            for el in ET.fromstring(z.read(name)).iter():
                if el.tag == "w" and el.text and el.get("punc") != "true":
                    words.append((float(el.get("starttime", 0) or 0), el.text.strip()))
            texts[spk] = " ".join(w for _, w in sorted(words))
            timed += words
        write_all(out, [w for _, w in sorted(timed, key=lambda t: t[0])], " ")
        with open(os.path.join(out, "ref_text.json"), "w", encoding="utf-8") as f:
            json.dump(texts, f, ensure_ascii=False, indent=0)
        n = sum(len(t.split()) for t in texts.values())
        print(f"ami {m}: {dur / 60:.1f} min, {len(texts)} speakers, {n} words")


def write_all(out, pieces, sep):
    """ref_all.txt: every speaker's text in time order (for speaker-agnostic WER/CER)."""
    with open(os.path.join(out, "ref_all.txt"), "w", encoding="utf-8") as f:
        f.write(sep.join(pieces) + "\n")


def parse_textgrid(text):
    """Minimal TextGrid (long format) reader -> [(tier_name, xmin, xmax, text)]."""
    out, tier = [], None
    xmin = xmax = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("name ="):
            tier = s.split("=", 1)[1].strip().strip('"')
        elif s.startswith("xmin ="):
            xmin = float(s.split("=")[1])
        elif s.startswith("xmax ="):
            xmax = float(s.split("=")[1])
        elif s.startswith("text =") and tier is not None:
            t = s.split("=", 1)[1].strip().strip('"').strip()
            if t:
                out.append((tier, xmin, xmax, t))
    return out


def prep_aishell4(meetings):
    tar_path = os.path.join(ROOT, "data/aishell4/test.tar.gz")
    want_wav, want_tg = {}, {}
    with tarfile.open(tar_path, "r:gz") as tf:
        names = []
        for mem in tf:
            names.append(mem.name)
            base = os.path.basename(mem.name)
            stem = os.path.splitext(base)[0]
            if not mem.isfile():
                continue
            if meetings and stem not in meetings:
                continue
            if base.endswith(".flac") or base.endswith(".wav"):
                want_wav[stem] = tf.extractfile(mem).read()
            elif base.endswith(".TextGrid"):
                want_tg[stem] = tf.extractfile(mem).read()
    if not meetings:
        print("no meetings given; available:", sorted({os.path.splitext(os.path.basename(n))[0] for n in names
                                                         if n.endswith(".TextGrid")}))
        return
    import io
    for m in meetings:
        out = os.path.join(ROOT, "data/diar/aishell4", m)
        os.makedirs(out, exist_ok=True)
        x, sr = sf.read(io.BytesIO(want_wav[m]), dtype="float32")
        dur = write_wav(os.path.join(out, "audio.wav"), x, sr)
        raw = want_tg[m]
        for enc in ("utf-8", "utf-16", "gbk"):
            try:
                tg = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        segs = parse_textgrid(tg)
        texts = {}
        with open(os.path.join(out, "ref.rttm"), "w") as f:
            for spk, a, b, t in sorted(segs, key=lambda s: s[1]):
                f.write(f"SPEAKER {m} 1 {a:.3f} {b - a:.3f} <NA> <NA> {spk} <NA> <NA>\n")
                # AISHELL-4 marks non-speech / unclear with tags like <sil> <%> <#>; drop them from text
                texts.setdefault(spk, []).append(re.sub(r"<[^>]*>", "", t))
        with open(os.path.join(out, "ref.uem"), "w") as f:
            f.write(f"{m} 1 0.000 {dur:.3f}\n")
        write_all(out, [re.sub(r"<[^>]*>", "", t) for _, a, _, t in sorted(segs, key=lambda s: s[1])], "")
        texts = {k: "".join(v) for k, v in texts.items()}
        with open(os.path.join(out, "ref_text.json"), "w", encoding="utf-8") as f:
            json.dump(texts, f, ensure_ascii=False, indent=0)
        n = sum(len(t) for t in texts.values())
        print(f"aishell4 {m}: {dur / 60:.1f} min ({sr} Hz, {x.shape[1] if x.ndim > 1 else 1} ch -> ch0), "
              f"{len(texts)} speakers, {len(segs)} segments, {n} chars")


if __name__ == "__main__":
    which, ms = sys.argv[1], sys.argv[2:]
    prep_ami(ms) if which == "ami" else prep_aishell4(ms)
