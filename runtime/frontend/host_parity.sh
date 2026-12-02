#!/usr/bin/env bash
# Build the front-end tool for the host (WSL) and compare it with the Python reference inputs.
#   bash runtime/frontend/host_parity.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build/host build/host/fe
g++ -O2 -std=c++17 -o build/host/frontend_tool runtime/frontend/frontend_tool.cc
PY=/root/venvs/moss/bin/python
EX=third_party/litert-moss/litert/samples/asr/moss_td/space/examples
for pair in "jfk:$EX/jfk.wav" "zh90s:data/audio/zh_first90s.wav"; do
  n="${pair%%:*}"; w="${pair#*:}"
  echo "== $n"
  build/host/frontend_tool prep "$w" models/frontend "build/host/fe/$n"
  $PY runtime/frontend/parity_check.py "build/host/fe/$n" "data/engine_inputs/$n"
done
echo "== decode check (phone tokens from earlier runs)"
build/host/frontend_tool decode benchmarks/results/s23/zh90s_tokens.bin models/frontend | head -4
