"""Convert tiny single-op modules to find which op's lowering breaks litert-torch conversion.
python conversion/litertlm/bisect_ops.py"""
import os
import sys

import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_litertlm_graphs  # noqa: E402,F401  (sets up sys.path + TF shim)
import litert_torch  # noqa: E402

X = torch.randn(1, 1, 4000)


class M(nn.Module):
    def __init__(self, f):
        super().__init__()
        self.f = f

    def forward(self, x):
        return self.f(x)


tbl = torch.randn(385, 8)
idx = torch.arange(386, dtype=torch.float32) % 385
cases = {
    "reflect_pad": lambda x: torch.nn.functional.pad(x, (200, 200), mode="reflect"),
    "log10_clamp": lambda x: torch.log10(torch.clamp(x.abs(), min=1e-10)),
    "global_max": lambda x: torch.maximum(x, x.max() - 8.0),
    "amax": lambda x: torch.maximum(x, x.amax(dim=(1, 2), keepdim=True) - 8.0),
    "index_select_i32": lambda x: torch.index_select(tbl, 0, (idx + x.sum() * 0).to(torch.int32)),
    "compare_bool_sum": lambda x: ((x > 0) & (x < 1)).to(torch.float32).sum(),
    "lt_bool_out": lambda x: torch.arange(386, dtype=torch.float32) < x.sum(),
}
class BoolIO(nn.Module):
    def forward(self, x, mask):
        n = mask.to(torch.float32).sum()
        return {"y": x * 2, "mask_out": (torch.arange(386, dtype=torch.float32) < n)[None]}


for name, kw in {"bool_in_bool_out": {"x": X, "mask": torch.ones(1, 386, dtype=torch.bool)}}.items():
    try:
        litert_torch.signature("encode", BoolIO().eval(), sample_kwargs=kw).convert()
        print(f"OK    {name}")
    except Exception as e:
        print(f"FAIL  {name}: {type(e).__name__}: {str(e).splitlines()[0][:110]}")
for name, f in cases.items():
    try:
        litert_torch.convert(M(f).eval(), (X,))
        print(f"OK    {name}")
    except Exception as e:
        print(f"FAIL  {name}: {type(e).__name__}: {str(e).splitlines()[0][:110]}")
