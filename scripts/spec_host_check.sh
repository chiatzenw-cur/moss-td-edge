#!/usr/bin/env bash
# Host check of exported spec graphs at one quantization: greedy vs speculative for each clip.
#   bash scripts/spec_host_check.sh q8 jfk zh90s
set -uo pipefail
Q="$1"; shift
cd "$(dirname "$0")/.."
PY=/root/venvs/moss/bin/python
for c in "$@"; do
  for m in greedy spec; do
    $PY conversion/spec/tflite_spec_host.py --inputs "data/engine_inputs/$c" --q "$Q" --mode "$m" \
        --ref "benchmarks/results/spec/${c}_f32.json" --out "benchmarks/results/spec/${c}_tflite_${Q}_${m}.json" 2>&1 \
      | grep -E "^RESULT|Error|Traceback" | sed "s/^/[$c $m] /"
  done
  $PY - "$c" "$Q" <<'EOF'
import json, sys
c, q = sys.argv[1], sys.argv[2]
g = json.load(open(f"benchmarks/results/spec/{c}_tflite_{q}_greedy.json", encoding="utf-8"))
s = json.load(open(f"benchmarks/results/spec/{c}_tflite_{q}_spec.json", encoding="utf-8"))
print(f"[{c}] {q}: spec == {q} greedy: {g['text'] == s['text']} | greedy passes {g['rounds']} -> spec {s['rounds']}"
      f" | tokens/round {s['tokens_per_round']:.2f} | {q} greedy == f32 torch greedy: {g.get('identical_to_torch_greedy')}")
EOF
done
