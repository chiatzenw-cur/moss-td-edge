#!/usr/bin/env bash
# Separate venv (~/venvs/lm) for the LiteRT-LM .litertlm builder/peek tools, kept apart from the export venv.
set -euo pipefail
[[ -d ~/venvs/lm ]] || python3 -m venv ~/venvs/lm
source ~/venvs/lm/bin/activate
pip install -q -U pip
pip install -q --retries 10 --timeout 30 litert-lm-builder 2>&1 | tail -2 || true
pip install -q --retries 10 --timeout 30 litert-lm 2>&1 | tail -2 || true
pip list 2>/dev/null | grep -iE "litert|protobuf|flatbuffers"
python - <<'EOF'
import importlib
for m in ("litert_lm_builder", "litert_lm_builder.litertlm_peek", "litert_lm", "litert_lm_cli"):
    try:
        importlib.import_module(m); print("OK  ", m)
    except Exception as e:
        print("MISS", m, type(e).__name__, str(e)[:80])
EOF
ls ~/venvs/lm/bin | grep -iE "litert|peek" || true
