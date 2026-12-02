#!/usr/bin/env bash
# One-time Python env for the host baseline (run inside WSL Ubuntu 24.04).
# Venv lives on the Linux filesystem (~/venvs/moss) for speed; the repo stays on E:.
set -euo pipefail
sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-venv ffmpeg
python3 -m venv ~/venvs/moss
source ~/venvs/moss/bin/activate
pip install -q -U pip
# Versions follow litert-moss/space/requirements.txt (ai-edge-litert pinned to the port's runtime).
pip install -q "ai-edge-litert==2.1.6" numpy soundfile ml_dtypes \
  "transformers>=5.13,<5.15" safetensors huggingface_hub
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
python -c "import ai_edge_litert, transformers, torch; print('env ok', transformers.__version__, torch.__version__)"
