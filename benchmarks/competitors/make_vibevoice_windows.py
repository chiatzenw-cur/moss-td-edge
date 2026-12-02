"""Cut a wav into VibeVoice-ASR-Streaming windows (model card protocol):
24 kHz mono, 26 frames x 3200 = 83200 samples per window, advance 22 x 3200 = 70400,
last window zero-padded. 16-bit PCM.

python make_vibevoice_windows.py in.wav out_dir/
"""
import os
import sys
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR, WIN, ADV = 24000, 26 * 3200, 22 * 3200

src, out_dir = sys.argv[1], sys.argv[2]
audio, sr = sf.read(src, dtype="float32")
if audio.ndim > 1:
    audio = audio.mean(axis=1)
if sr != SR:
    g = gcd(sr, SR)
    audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
os.makedirs(out_dir, exist_ok=True)
n, pos = 0, 0
while pos < len(audio):
    w = audio[pos:pos + WIN]
    w = np.pad(w, (0, WIN - len(w)))
    sf.write(os.path.join(out_dir, f"w{n:03d}.wav"), w, SR, subtype="PCM_16")
    n, pos = n + 1, pos + ADV
print(f"{n} windows, audio {len(audio) / SR:.2f}s -> {out_dir}")
