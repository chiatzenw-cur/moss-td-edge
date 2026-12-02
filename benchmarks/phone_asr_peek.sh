#!/system/bin/sh
# Progress of a running eval: per-clip latencies, last outputs, SoC temperature, top processes.
#   adb shell sh /data/local/tmp/vv/phone_asr_peek.sh asr_mossv2_en_us
cd /data/local/tmp/vv
F=${1}.jsonl
echo "clips: $(wc -l < $F)  soc=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C"
grep -o '"latency_s":[0-9.]*' $F | cut -d: -f2 | tr '\n' ' '; echo
tail -2 $F | cut -c1-400
top -b -n 1 -m 6 | tail -7
