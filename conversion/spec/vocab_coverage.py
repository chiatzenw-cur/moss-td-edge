"""How much of a transcript can the DFlash v1 draft (48k vocab) even propose?
python conversion/spec/vocab_coverage.py benchmarks/results/spec/zh90s_f32.json"""
import json
import sys

from safetensors.torch import load_file
from transformers import AutoTokenizer

res = json.load(open(sys.argv[1], encoding="utf-8"))
tok = AutoTokenizer.from_pretrained("/root/models/reference", trust_remote_code=True)
t2d = load_file("/root/models/dflash/model.safetensors")["t2d"].bool()
ids = tok.encode(res["greedy"]["text"], add_special_tokens=False)
miss = [i for i in ids if not bool(t2d[i])]
print(f"tokens={len(ids)} outside_draft_vocab={len(miss)} ({100 * len(miss) / len(ids):.1f}%)")
print("examples:", " ".join(sorted({tok.decode([i]) for i in miss}))[:400])
