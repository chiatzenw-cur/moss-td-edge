"""List tensors in a safetensors file (layer 0 only for repeated blocks).
python conversion/spec/inspect_ckpt.py /root/models/dflash/model.safetensors [prefix-filter]"""
import re
import sys

from safetensors import safe_open

f = safe_open(sys.argv[1], "pt")
flt = sys.argv[2] if len(sys.argv) > 2 else ""
for k in sorted(f.keys()):
    if flt and flt not in k:
        continue
    m = re.search(r"layers\.(\d+)\.", k)
    if m and m.group(1) != "0":
        continue
    s = f.get_slice(k)
    print(f"{k:70s} {str(tuple(s.get_shape())):24s} {s.get_dtype()}")
