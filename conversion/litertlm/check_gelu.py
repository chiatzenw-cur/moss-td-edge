"""Max abs error of the erf-free GELU variants vs torch's exact GELU (float64 reference) over [-12, 12]."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_litertlm_graphs as g  # noqa: E402

x = torch.linspace(-12, 12, 200001, dtype=torch.float32)
ref = torch.nn.functional.gelu(x.double())
for name, fn in g.GELU_IMPLS.items():
    print(f"{name:10s} max|err| = {(fn(x).double() - ref).abs().max().item():.2e}")
