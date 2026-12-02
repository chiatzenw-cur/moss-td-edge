#!/usr/bin/env bash
# Export LiteRT-LM audio-encoder variants (GELU mode x quantization) and check each against the reference path.
#   bash scripts/export_encoder_variants.sh "exact tanh" "weight_only_int8 dynamic_int8"
set -uo pipefail
GELUS="${1:-exact tanh}"; QS="${2:-weight_only_int8 dynamic_int8}"
cd "$(dirname "$0")/.."
PY=/root/venvs/moss/bin/python
for G in $GELUS; do
  for Q in $QS; do
    echo "=== encoder gelu=$G quantize=$Q"
    /usr/bin/time -f "  wall %es, peak RSS %M KB" $PY conversion/litertlm/export_litertlm_graphs.py \
      --component encoder --quantize "$Q" --gelu "$G" 2>&1 | grep -E "exported:|Error|Traceback|wall" || true
    S=$([ "$Q" = weight_only_int8 ] && echo w8 || echo q8); T=$([ "$G" = exact ] && echo "" || echo "_$G")
    F=/root/models/lm/moss_td_lm_audio_encoder_${S}${T}.tflite
    $PY conversion/litertlm/verify_encoder_tflite.py "$F" 2>&1 | grep -E "cos|Error|Traceback"
    $PY scripts/tflite_ops.py "$F" 2>/dev/null | head -5
  done
done
