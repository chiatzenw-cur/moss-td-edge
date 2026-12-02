#!/system/bin/sh
# Long-audio run: windowing + cross-window speaker linking, fully on device. Detached-friendly.
#   adb shell 'cd /data/local/tmp/moss && rm -f long.done && (nohup sh phone_long.sh > long.log 2>&1 &)'
cd /data/local/tmp/moss
chmod +x moss_td_engine
COMMON="--frontend frontend --threads 4 --weight-cache --encoder moss_td_encoder_q8.tflite \
  --embedder moss_td_embedder_spec_q8.tflite --decoder moss_td_decoder_spec_q8_ekv2048.tflite \
  --draft moss_td_dflash2_q8_ekv2048.tflite --selector moss_td_dflash2_selector_f16.bin \
  --speaker wespeaker_emb_fp16.tflite"
settle() { i=0; while [ $i -lt 120 ]; do t=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000)); \
  l=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1); [ $t -lt 45 ] && [ $l -lt 3 ] && return 0; sleep 5; i=$((i+1)); done; }
for C in ${CLIPS:-stage2_zh_16min stage2_en_16min}; do
  echo "=== $C"
  settle
  LD_LIBRARY_PATH=. ./moss_td_engine --wav $C.wav $COMMON --out ${C}.bin --text ${C}.txt \
    --dump-units ${C}_units.json 2>&1 | grep -E "\[win|\[speakers|E2E|STATS|SPEC|FATAL|rror"
done
touch long.done
