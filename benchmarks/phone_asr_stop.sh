#!/system/bin/sh
# Stop every ASR-matrix process on the phone (runner scripts and the driver), without matching this script itself.
#   adb shell sh /data/local/tmp/vv/phone_asr_stop.sh [--clean TAGPREFIX]
for pat in phone_after.sh phone_asr_matrix.sh phone_asr_eval.sh litertlm_audio_bench; do
  for p in $(ps -A -o PID,ARGS | grep "$pat" | grep -v grep | grep -v phone_asr_stop | awk '{print $1}'); do
    kill "$p" 2>/dev/null
  done
done
sleep 2
ps -A -o PID,ARGS | grep -E 'phone_a|litertlm_audio' | grep -v grep | grep -v phone_asr_stop
if [ "$1" = "--clean" ] && [ -n "$2" ]; then
  cd /data/local/tmp/vv && rm -f asr_$2* matrix.done && echo "removed asr_$2*"
fi
echo stopped
