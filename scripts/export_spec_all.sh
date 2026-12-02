#!/usr/bin/env bash
# Export all speculative-decoding artifacts at one quantization level.
#   bash scripts/export_spec_all.sh [none|dynamic_int8|dynamic_int4_block32] [kv_len]
set -euo pipefail
Q="${1:-none}"; KV="${2:-2048}"
cd "$(dirname "$0")/.."
PY=/root/venvs/moss/bin/python
for c in selector embedder draft decoder; do
  [[ "$c" == selector && "$Q" != none ]] && continue
  echo "=== $c ($Q, kv $KV)"
  /usr/bin/time -f "  [$c] wall %es, peak RSS %M KB" \
    $PY conversion/spec/export_spec.py --component "$c" --quantize "$Q" --kv-len "$KV" 2>&1 \
    | grep -E "exported:|Error|error|Traceback|\[$c\]" || true
done
ls -la /root/models/spec
