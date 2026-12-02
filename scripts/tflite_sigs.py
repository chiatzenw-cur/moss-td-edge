"""List signature inputs/outputs (name, dtype, shape) straight from a .tflite flatbuffer, without loading weights
(works for graphs whose weights were externalized into a separate .litertlm section).
python scripts/tflite_sigs.py model.tflite [more.tflite ...]"""
import sys

import numpy as np
from ai_edge_litert import schema_py_generated as fb

TYPES = {v: k for k, v in fb.TensorType.__dict__.items() if not k.startswith("_")}

for path in sys.argv[1:]:
    buf = open(path, "rb").read()
    m = fb.Model.GetRootAsModel(buf, 0)
    print(f"### {path.rsplit('/', 1)[-1]}  ({m.SignatureDefsLength()} signatures, {m.SubgraphsLength()} subgraphs)")
    for s in range(m.SignatureDefsLength()):
        sd = m.SignatureDefs(s)
        sg = m.Subgraphs(sd.SubgraphIndex())
        print(f"  == {sd.SignatureKey().decode()}")
        for kind, n, get in (("in ", sd.InputsLength(), sd.Inputs), ("out", sd.OutputsLength(), sd.Outputs)):
            rows = []
            for i in range(n):
                tm = get(i)
                t = sg.Tensors(tm.TensorIndex())
                shape = list(t.ShapeAsNumpy()) if t.ShapeLength() else []
                rows.append((tm.Name().decode(), TYPES.get(t.Type(), t.Type()), shape))
            kv = [r for r in rows if "kv_cache" in r[0] or "param_tensor" in r[0]]
            for r in rows:
                if r in kv[1:]:
                    continue
                print(f"    {kind} {r[0]:28s} {r[1]:8s} {r[2]}")
            if len(kv) > 1:
                print(f"    {kind} ... {len(kv)} kv/param tensors total")
