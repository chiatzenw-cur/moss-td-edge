"""Op histogram of a .tflite (all subgraphs), straight from the flatbuffer.
python scripts/tflite_ops.py model.tflite"""
import collections
import sys

from ai_edge_litert import schema_py_generated as fb

NAMES = {v: k for k, v in fb.BuiltinOperator.__dict__.items() if not k.startswith("_")}

for path in sys.argv[1:]:
    m = fb.Model.GetRootAsModel(open(path, "rb").read(), 0)
    codes = []
    for i in range(m.OperatorCodesLength()):
        oc = m.OperatorCodes(i)
        b = max(oc.BuiltinCode(), oc.DeprecatedBuiltinCode())
        codes.append(oc.CustomCode().decode() if oc.CustomCode() else NAMES.get(b, str(b)))
    cnt = collections.Counter()
    for s in range(m.SubgraphsLength()):
        sg = m.Subgraphs(s)
        for o in range(sg.OperatorsLength()):
            cnt[codes[sg.Operators(o).OpcodeIndex()]] += 1
    print(f"### {path.rsplit('/', 1)[-1]}: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common(14)))
