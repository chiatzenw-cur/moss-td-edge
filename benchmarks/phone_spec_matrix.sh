#!/system/bin/sh
# Run the greedy-vs-spec matrix detached from adb (survives USB drops). Writes matrix.log, then matrix.done.
#   adb shell 'cd /data/local/tmp/moss && rm -f matrix.done && (nohup sh phone_spec_matrix.sh zh90s jfk > matrix.log 2>&1 &)'
cd /data/local/tmp/moss
# XNNPACK weight caches are keyed by file path: drop caches of graphs that were re-exported.
rm -f moss_td_dflash2_q8_ekv2048.tflite.xnncache
run() {  # $1 = clip, $2 = decoder, $3 = extra flags
  echo "##### CLIP=$1 DEC=$2 EXTRA=$3"
  DEC=$2 EXTRA=$3 sh phone_spec_bench.sh $1 4 both
}
for C in "$@"; do
  run $C moss_td_decoder_spec_q8_ekv2048.tflite "--weight-cache"
  run $C moss_td_decoder_spec_q4b32_ekv2048.tflite "--weight-cache"
done
sh phone_diag.sh 3 | grep -E "Killing|reaped|moss" || true
touch matrix.done
