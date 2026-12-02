"""C++ Kaldi fbank vs torchaudio reference, and the resulting WeSpeaker embedding cosine.
python runtime/frontend/spk_parity.py build/host/spkref/cpp_fbank.f32 build/host/spkref"""
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter

cpp = np.fromfile(sys.argv[1], np.float32).reshape(500, 80)
ref = np.fromfile(sys.argv[2] + "/spk_ref_fbank.f32", np.float32).reshape(500, 80)
emb_ref = np.fromfile(sys.argv[2] + "/spk_ref_emb.f32", np.float32)
d = np.abs(cpp - ref)
print(f"fbank max_abs_diff={d.max():.2e} mean_abs_diff={d.mean():.2e} (ref range {ref.min():.1f}..{ref.max():.1f})")
it = Interpreter(model_path="models/speaker/wespeaker_emb_fp16.tflite")
it.allocate_tensors()
it.set_tensor(it.get_input_details()[0]["index"], cpp[None])
it.invoke()
e = it.get_tensor(it.get_output_details()[0]["index"])[0]
e /= np.linalg.norm(e)
print(f"embedding cosine(cpp_fbank, ref) = {float(e @ emb_ref):.6f}")
