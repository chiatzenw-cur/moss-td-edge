#!/system/bin/sh
# Latency of the .litertlm audio-encoder graph variants (CPU XNNPACK / GPU) with benchmark_model.
#   adb shell sh /data/local/tmp/moss/phone_lm_encoder.sh [cpu|gpu|all] [graph ...]
cd /data/local/tmp/moss
chmod +x bm
W=${1:-all}; shift
GRAPHS=${*:-moss_td_lm_audio_encoder_w8.tflite moss_td_lm_audio_encoder_q8.tflite}
F='Inference timings|Peak memory|Segmentation|FATAL|ERROR|rror|nodes delegated|Replacing'
for G in $GRAPHS; do
  [ -f $G ] || continue
  if [ $W = all ] || [ $W = cpu ]; then
    echo "=== $G cpu (4 thr) soc=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C"
    ./bm --graph=$G --signature_to_run_for=encode --num_threads=4 --num_runs=3 --warmup_runs=1 \
      --report_peak_memory_footprint=true 2>&1 | grep -E "$F" | cut -c1-200 | tail -4
  fi
  if [ $W = all ] || [ $W = gpu ]; then
    echo "=== $G gpu soc=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C"
    ./bm --graph=$G --signature_to_run_for=encode --use_gpu=true --num_runs=3 --warmup_runs=1 \
      --report_peak_memory_footprint=true 2>&1 | grep -E "$F" | cut -c1-200 | tail -6
  fi
done
