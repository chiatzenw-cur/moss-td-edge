#!/system/bin/sh
# One-line-per-run status of the ASR matrix: clips done, mean latency, state. Used for progress/ETA reports.
#   adb shell sh /data/local/tmp/vv/phone_asr_status.sh
cd /data/local/tmp/vv
echo "now=$(date +%T) soc=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C"
for T in mossv2 gemma3n_e2b gemma4_e4b mossv2b; do
  for L in cmn_hans_cn en_us; do
    F=asr_${T}_${L}.jsonl
    if [ -f $F ]; then
      n=$(wc -l < $F); e=$(grep -c '"error"' $F)
      m=$(grep -o '"latency_s":[0-9.]*' $F | cut -d: -f2 | awk '{s+=$1} END {if (NR) printf "%.2f", s/NR; else print "-"}')
      st=$([ -f asr_${T}_${L}.done ] && echo done || echo running)
      echo "$T $L $n $e $m $st"
    else
      echo "$T $L 0 0 - queued"
    fi
  done
done
tail -1 matrix.out 2>/dev/null
