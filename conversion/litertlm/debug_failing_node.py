"""Convert the LiteRT-LM audio encoder and report the FX node whose lowering raises.
python conversion/litertlm/debug_failing_node.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import export_litertlm_graphs as g  # noqa: E402
import litert_torch  # noqa: E402
from litert_torch.backend import export as be  # noqa: E402

cls = next(c for c in vars(be).values() if isinstance(c, type) and "run_node" in vars(c))
orig = cls.run_node


def run_node(self, node):
    try:
        return orig(self, node)
    except Exception:
        meta = node.meta.get("val")
        shapes = getattr(meta, "shape", None)
        print(f"FAILING NODE: {node.name} target={node.target} out={shapes} dtype={getattr(meta, 'dtype', None)}")
        print("  args:", [(getattr(a, 'name', a), getattr(getattr(a, 'meta', {}).get('val', None), 'dtype', None))
                         for a in node.args if hasattr(a, 'name')])
        print("  stack:", (node.meta.get("stack_trace") or "").strip().splitlines()[-2:])
        raise


cls.run_node = run_node
m = g.LMAudioEncoder("/root/models/reference", "models/litert/tokenizer")
kw = {"audio": torch.zeros(1, g.N_SLOTS, g.FRAME), "mask": torch.ones(1, g.N_SLOTS, dtype=torch.bool)}
try:
    litert_torch.signature("encode", m, sample_kwargs=kw).convert()
    print("converted OK (float, no quantization)")
except Exception as e:
    print("ERROR", type(e).__name__, str(e).splitlines()[0][:120])
