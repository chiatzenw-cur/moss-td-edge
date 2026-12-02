#!/usr/bin/env bash
# Vendor torchaudio's pure-PyTorch kaldi.fbank as a parity reference without installing torchaudio
# (no torchaudio wheel exists for the torch version litert-torch pins). Extracts one file to ~/ref/kaldi_ref.py.
set -euo pipefail
mkdir -p ~/ref/wheel && cd ~/ref/wheel
/root/venvs/moss/bin/pip download -q --no-deps --retries 10 torchaudio==2.11.1 \
  --index-url https://download.pytorch.org/whl/cpu -d .
W=$(ls torchaudio-*.whl | head -1)
/root/venvs/moss/bin/python - "$W" <<'EOF'
import sys, zipfile
z = zipfile.ZipFile(sys.argv[1])
src = z.read("torchaudio/compliance/kaldi.py").decode()
open("/root/ref/kaldi_ref.py", "w").write(src)
print("extracted", len(src), "bytes")
EOF
grep -nE "^import|^from" ~/ref/kaldi_ref.py
