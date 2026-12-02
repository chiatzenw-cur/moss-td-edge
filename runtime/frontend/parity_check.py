"""Compare C++ front-end outputs with the Python reference (prep_engine_inputs.py files).
python runtime/frontend/parity_check.py <cpp_prefix> <python_prefix>"""
import sys

import numpy as np

cpp, ref = sys.argv[1], sys.argv[2]
for suf, dt in (("_lens.bin", np.int32), ("_ids.bin", np.int32)):
    a, b = np.fromfile(cpp + suf, dt), np.fromfile(ref + suf, dt)
    print(f"{suf:10s} identical={a.shape == b.shape and bool((a == b).all())} len={len(a)}/{len(b)}")
a = np.fromfile(cpp + "_mel.bin", np.float32)
b = np.fromfile(ref + "_mel.bin", np.float32)
d = np.abs(a - b)
print(f"_mel.bin   shape_ok={a.shape == b.shape} max_abs_diff={d.max():.2e} mean_abs_diff={d.mean():.2e}")
