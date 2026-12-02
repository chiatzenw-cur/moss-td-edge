"""Which ops in the LiteRT-LM audio encoder graph go through litert-torch's JAX fallback (the failing path)?
python conversion/litertlm/debug_lowering.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_litertlm_graphs as g  # noqa: E402
from litert_torch.backend.lowerings import registry  # noqa: E402

m = g.LMAudioEncoder("/root/models/reference", "models/litert/tokenizer")
kw = {"audio": torch.zeros(1, g.N_SLOTS, g.FRAME), "mask": torch.ones(1, g.N_SLOTS, dtype=torch.bool)}
ep = torch.export.export(m, (), kw).run_decompositions()
ops = {}
for n in ep.graph.nodes:
    if n.op == "call_function":
        ops[str(n.target)] = n.target
reg = getattr(registry, "global_registry", None) or getattr(registry, "_registry", None)
for name, t in sorted(ops.items()):
    impl = None
    try:
        impl = registry.lookup(t) if hasattr(registry, "lookup") else None
    except Exception:
        impl = None
    mod = getattr(impl, "__module__", "?") if impl else "?"
    flag = "JAX" if "jax" in mod else ("native" if impl else "unknown")
    print(f"{flag:8s} {name:60s} {mod}")
