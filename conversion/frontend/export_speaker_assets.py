"""Speaker-embedding front-end assets + parity references (WeSpeaker ResNet34, litert-community/Speaker-Diarization-LiteRT).

  kaldi_mel_80x257.f32   torchaudio.compliance.kaldi mel banks for fbank(80 bins, 25/10 ms, 512-pt FFT), padded
                          with the Nyquist column, row-major [80][257]
  --ref-wav W           also writes <out>/spk_ref_fbank.f32 ([500,80], CMN'd, exactly as the model card) and
                          <out>/spk_ref_emb.f32 ([256], L2-normalized) for the first 5.015 s of W

The reference kaldi.py is vendored by scripts/get_kaldi_ref.sh (no torchaudio wheel for our torch version);
its only torchaudio use is the MFCC DCT, so a stub module stands in.
"""
import argparse
import importlib.util
import os
import sys
import types

import numpy as np
import soundfile as sf
import torch

sys.modules.setdefault("torchaudio", types.ModuleType("torchaudio"))
spec = importlib.util.spec_from_file_location("kaldi_ref", os.path.expanduser("~/ref/kaldi_ref.py"))
kaldi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kaldi)

SNIP = 80240  # 5.015 s -> 500 frames


def ref_fbank(snip: np.ndarray) -> np.ndarray:
    fb = kaldi.fbank(torch.tensor(snip[None]) * 32768, num_mel_bins=80, frame_length=25.0, frame_shift=10.0,
                     dither=0.0, window_type="hamming", sample_frequency=16000)
    return (fb - fb.mean(0, keepdim=True)).numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/frontend")
    ap.add_argument("--model", default="models/speaker/wespeaker_emb_fp16.tflite")
    ap.add_argument("--ref-wav", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    banks, _ = kaldi.get_mel_banks(80, 512, 16000.0, 20.0, 0.0, 100.0, -500.0, 1.0)  # (80, 256)
    banks = torch.nn.functional.pad(banks, (0, 1), mode="constant", value=0).numpy().astype(np.float32)
    assert banks.shape == (80, 257)
    banks.tofile(os.path.join(a.out, "kaldi_mel_80x257.f32"))
    print("banks", banks.shape)
    if a.ref_wav:
        wav, sr = sf.read(a.ref_wav, dtype="float32")
        assert sr == 16000
        snip = np.resize(wav[:SNIP], SNIP).astype(np.float32)
        fb = ref_fbank(snip)
        assert fb.shape == (500, 80), fb.shape
        fb.tofile(os.path.join(a.out, "spk_ref_fbank.f32"))
        from ai_edge_litert.interpreter import Interpreter
        it = Interpreter(model_path=a.model)
        it.allocate_tensors()
        it.set_tensor(it.get_input_details()[0]["index"], fb[None])
        it.invoke()
        e = it.get_tensor(it.get_output_details()[0]["index"])[0]
        e = (e / np.linalg.norm(e)).astype(np.float32)
        e.tofile(os.path.join(a.out, "spk_ref_emb.f32"))
        print("ref fbank", fb.shape, "emb", e.shape, "io", it.get_input_details()[0]["shape"],
              it.get_output_details()[0]["shape"])


if __name__ == "__main__":
    main()
