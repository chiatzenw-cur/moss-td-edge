"""Print signatures and their input/output tensors: python scripts/inspect_tflite.py model.tflite"""
import sys

from ai_edge_litert.interpreter import Interpreter

it = Interpreter(model_path=sys.argv[1])
for name, sig in it.get_signature_list().items():
    r = it.get_signature_runner(name)
    print(f"== {name}")
    for k, d in r.get_input_details().items():
        print(f"  in  {k:24s} {d['dtype'].__name__:8s} {list(d['shape'])}")
    outs = r.get_output_details()
    kv = [k for k in outs if k.startswith("kv_")]
    for k, d in outs.items():
        if k in kv[2:]:
            continue
        print(f"  out {k:24s} {d['dtype'].__name__:8s} {list(d['shape'])}")
    if len(kv) > 2:
        print(f"  ... {len(kv)} kv outputs total")
