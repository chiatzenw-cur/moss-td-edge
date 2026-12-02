#!/system/bin/sh
# Fully on-device pipeline: WAV -> native front end -> encoder -> prefill -> speculative decode -> transcript.
#   adb shell sh /data/local/tmp/moss/phone_e2e.sh <wav> <tag> [decoder] [spec|greedy]
cd /data/local/tmp/moss
chmod +x moss_td_engine
W=$1; TAG=$2; DEC=${3:-moss_td_decoder_spec_q8_ekv2048.tflite}; MODE=${4:-spec}
SPEC=""
[ "$MODE" = spec ] && SPEC="--draft moss_td_dflash2_q8_ekv2048.tflite --selector moss_td_dflash2_selector_f16.bin"
echo "=== $TAG ($DEC, $MODE) soc_temp=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C"
LD_LIBRARY_PATH=. ./moss_td_engine --wav "$W" --frontend frontend --threads 4 --weight-cache \
  --encoder moss_td_encoder_q8.tflite --embedder moss_td_embedder_spec_q8.tflite --decoder $DEC $SPEC \
  --out ${TAG}_e2e.bin --text ${TAG}_e2e.txt 2>&1 | grep -E "\[frontend\]|STATS|SPEC|E2E|FATAL|rror"
