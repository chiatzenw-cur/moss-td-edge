#!/system/bin/sh
# On-device greedy vs speculative (DFlash2) with the same q8 graphs.
#   adb push benchmarks/phone_spec_bench.sh /data/local/tmp/moss/
#   adb shell sh /data/local/tmp/moss/phone_spec_bench.sh <clip> [threads] [greedy|spec|both]
cd /data/local/tmp/moss
chmod +x moss_td_engine
# EXTRA="--weight-cache" etc. is appended to every engine call
DEC=${DEC:-moss_td_decoder_spec_q8_ekv2048.tflite}
C=$1; T=${2:-4}; M=${3:-both}
COMMON="--encoder moss_td_encoder_q8.tflite --embedder moss_td_embedder_spec_q8.tflite \
  --decoder $DEC --mel ${C}_mel.bin --toklens ${C}_lens.bin \
  --ids ${C}_ids.bin --threads $T $EXTRA"
temp() { echo "  soc_temp=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C load1=$(cut -d' ' -f1 /proc/loadavg) avail_mb=$(($(grep MemAvailable /proc/meminfo | tr -s ' ' | cut -d' ' -f2)/1024))"; }
# Benchmark hygiene: wait (max 10 min) until the SoC is < 45C and the 1-min load < 3.
settle() {
  i=0
  while [ $i -lt 120 ]; do
    t=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))
    l=$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)
    [ $t -lt 45 ] && [ $l -lt 3 ] && return 0
    sleep 5; i=$((i+1))
  done
  echo "  WARNING: did not settle (temp=${t}C load=${l})"
}
if [ "$M" != spec ]; then
  settle; echo "=== $C greedy ($DEC $EXTRA)"; temp
  LD_LIBRARY_PATH=. ./moss_td_engine $COMMON --out ${C}_greedy.bin 2>&1 | grep -E "STATS|FATAL|not found"

fi
if [ "$M" != greedy ]; then
  settle; echo "=== $C spec ($DEC $EXTRA)"; temp
  LD_LIBRARY_PATH=. ./moss_td_engine $COMMON --draft moss_td_dflash2_q8_ekv2048.tflite \
    --selector moss_td_dflash2_selector_f16.bin --out ${C}_spec.bin 2>&1 | grep -E "STATS|SPEC|FATAL|not found|KV full"
fi
if [ "$M" = both ]; then
  if cmp -s ${C}_greedy.bin ${C}_spec.bin; then echo "IDENTICAL tokens: yes"; else echo "IDENTICAL tokens: NO"; fi
fi
