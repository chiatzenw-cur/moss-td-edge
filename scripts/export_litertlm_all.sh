#!/usr/bin/env bash
# Export the three LiteRT-LM sections (q8 by default) into /root/models/lm.
#   bash scripts/export_litertlm_all.sh [dynamic_int8|dynamic_int4_block32] [kv_len]
set -euo pipefail
Q="${1:-dynamic_int8}"; KV="${2:-1024}"
cd "$(dirname "$0")/.."
for c in encoder embedder decoder; do
  echo "=== $c ($Q)"
  /usr/bin/time -f "  [$c] wall %es, peak RSS %M KB" /root/venvs/moss/bin/python \
    conversion/litertlm/export_litertlm_graphs.py --component "$c" --quantize "$Q" --kv-len "$KV" 2>&1 \
    | grep -E "exported:|Error|Traceback|File \"|\[$c\]" || true
done
ls -la /root/models/lm
