#!/usr/bin/env bash
# Install host-baseline Python deps into ~/venvs/moss (WSL). Retries for flaky WSL NAT networking.
set -euo pipefail
[[ -d ~/venvs/moss ]] || python3 -m venv ~/venvs/moss
source ~/venvs/moss/bin/activate
PIP=(pip install --progress-bar off --retries 10 --timeout 30)
"${PIP[@]}" "ai-edge-litert==2.1.6" numpy soundfile ml_dtypes "transformers>=5.13,<5.15" safetensors huggingface_hub
"${PIP[@]}" torch --index-url https://download.pytorch.org/whl/cpu
python -c "import ai_edge_litert, transformers, torch; print('ENV OK', transformers.__version__, torch.__version__)"
