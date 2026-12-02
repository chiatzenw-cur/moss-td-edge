"""Fixed FLEURS test subset for on-device ASR comparison (human transcripts, CC-BY-4.0).

python benchmarks/eval/fleurs_prep.py --lang cmn_hans_cn --n 100
  reads  data/fleurs/<lang>/test.tsv + test.tar.gz (from huggingface.co/datasets/google/fleurs)
  writes data/fleurs/eval/<lang>/<id>.wav, list_phone.txt (paths on the phone), refs.jsonl

Selection is deterministic: one recording per sentence id (the first in the tsv), clips <= 29.5 s (one MOSS-TD window),
sorted by id, first N. Same clips for every model.
"""
import argparse
import csv
import json
import os
import tarfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
PHONE_DIR = "/data/local/tmp/vv/fleurs"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--max-seconds", type=float, default=29.5)
    a = ap.parse_args()
    src = os.path.join(ROOT, "data/fleurs", a.lang)
    out = os.path.join(ROOT, "data/fleurs/eval", a.lang)
    os.makedirs(out, exist_ok=True)

    rows, seen = [], set()
    with open(os.path.join(src, "test.tsv"), encoding="utf-8") as f:
        for r in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            sid, fname, raw, norm, nsamp = r[0], r[1], r[2], r[3], int(r[5])
            if sid in seen or nsamp / 16000 > a.max_seconds:
                continue
            seen.add(sid)
            rows.append({"id": int(sid), "file": fname, "raw": raw, "norm": norm, "seconds": nsamp / 16000})
    rows = sorted(rows, key=lambda x: x["id"])[: a.n]
    want = {r["file"]: r for r in rows}

    with tarfile.open(os.path.join(src, "test.tar.gz"), "r:gz") as tf:
        for m in tf:
            base = os.path.basename(m.name)
            if m.isfile() and base in want:
                data = tf.extractfile(m).read()
                with open(os.path.join(out, f"{want[base]['id']}.wav"), "wb") as g:
                    g.write(data)
    missing = [r["file"] for r in rows if not os.path.exists(os.path.join(out, f"{r['id']}.wav"))]
    assert not missing, f"missing in tar: {missing[:5]}"

    with open(os.path.join(out, "refs.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "list_phone.txt"), "w", newline="\n") as f:
        for r in rows:
            f.write(f"{PHONE_DIR}/{a.lang}/{r['id']}.wav\n")
    secs = sum(r["seconds"] for r in rows)
    print(f"{a.lang}: {len(rows)} clips, {secs / 60:.1f} min audio, mean {secs / len(rows):.1f} s -> {out}")


if __name__ == "__main__":
    main()
