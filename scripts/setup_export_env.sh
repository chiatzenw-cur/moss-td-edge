#!/usr/bin/env bash
# Export toolchain (WSL): litert-torch (the port used 0.9.1) + original MOSS-TD checkpoint on ext4.
set -euo pipefail
source ~/venvs/moss/bin/activate
PIP=(pip install --progress-bar off --retries 10 --timeout 30 --no-cache-dir)
# litert-torch 0.9.1 pins torch 2.12.1; install the CPU wheel first so pip doesn't pull the multi-GB CUDA build.
"${PIP[@]}" "torch==2.12.1" --index-url https://download.pytorch.org/whl/cpu
"${PIP[@]}" "litert-torch==0.9.1" --extra-index-url https://download.pytorch.org/whl/cpu
python -c "import litert_torch; print('litert_torch', getattr(litert_torch, '__version__', '?'))"
hf download OpenMOSS-Team/MOSS-Transcribe-Diarize --local-dir ~/models/reference
du -sh ~/models/reference
echo EXPORT ENV OK
