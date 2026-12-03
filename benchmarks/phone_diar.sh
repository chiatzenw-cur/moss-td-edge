#!/system/bin/sh
# Meeting-level speaker-attributed transcription on device (C++ engine: spec decoding + windowing + speaker linking).
#   adb shell "cd /data/local/tmp/moss && setsid nohup sh phone_diar.sh ami_ES2004a ami_IS1009a ... > diar.out 2>&1 < /dev/null &"
# Each <name>.wav -> diar/<name>.txt (transcript) + diar/<name>.log (per-window + E2E stats); touches diar/<name>.done.
cd /data/local/tmp/moss
chmod +x moss_td_engine
mkdir -p diar
COMMON="--frontend frontend --threads 4 --weight-cache --encoder moss_td_encoder_q8.tflite \
  --embedder moss_td_embedder_spec_q8.tflite --decoder moss_td_decoder_spec_q8_ekv2048.tflite \
  --draft moss_td_dflash2_q8_ekv2048.tflite --selector moss_td_dflash2_selector_f16.bin \
  --speaker wespeaker_emb_fp16.tflite"
settle() { i=0; while [ $i -lt 72 ]; do t=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000)); \
  [ $t -lt 42 ] && break; sleep 5; i=$((i+1)); done; echo "settled at ${t}C after $((i*5)) s"; }
for C in "$@"; do
  [ -f diar/$C.done ] && { echo "skip $C"; continue; }
  echo "=== $C start $(date +%T)"
  settle
  LD_LIBRARY_PATH=. ./moss_td_engine --wav diar/$C.wav $COMMON --out diar/$C.bin --text diar/$C.txt \
    --dump-units diar/${C}_units.json > diar/$C.log 2>&1
  echo "exit=$? end $(date +%T)"; grep -E "E2E|STATS|speakers\]|FATAL" diar/$C.log
  touch diar/$C.done
done
echo ALL DONE
