"""Cut a [start, end) second range from a wav: python scripts/cut_wav.py in.wav out.wav START END"""
import sys

import soundfile as sf

src, dst, start, end = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
audio, sr = sf.read(src)
sf.write(dst, audio[int(start * sr):int(end * sr)], sr)
print(f"wrote {dst}: {end - start:.1f}s @ {sr} Hz")
