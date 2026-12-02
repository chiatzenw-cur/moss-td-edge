#!/system/bin/sh
# MOSS-TD .litertlm through the stock LiteRT-LM Android runtime (C API driver), one clip per conversation.
#   adb shell sh /data/local/tmp/vv/phone_litertlm.sh [cpu|gpu]
cd /data/local/tmp/vv
chmod +x litertlm_audio_bench
B=${1:-cpu}
for W in jfk16k.wav zh_first30s.wav; do
  D=$( [ $W = jfk16k.wav ] && echo 11.0 || echo 30.0 )
  echo "=== $W ($B) soc_temp=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C"
  ./litertlm_audio_bench --model MOSS-TD-Edge_q8.litertlm --backend $B --threads 4 --max-tokens 1024 \
    --audio-seconds $D --out moss_${W%.wav}_$B.txt $W > run_moss.log 2>&1
  echo "exit=$?"; grep -E "FATAL|Failed|rror|\[init\]|\[win|STATS" run_moss.log | grep -v NPU | cut -c1-400
done
