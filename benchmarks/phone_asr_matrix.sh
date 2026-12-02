#!/system/bin/sh
# Head-to-head on the FLEURS subsets, one model at a time, with a cool-down gate between runs (SoC < COOL C or 6 min).
#   adb shell "cd /data/local/tmp/vv && nohup sh phone_asr_matrix.sh > matrix.out 2>&1 < /dev/null &"
# Gemma files are read in place from Gallery's storage (downloaded in the app, license accepted there).
cd /data/local/tmp/vv
G=/sdcard/Android/data/com.google.ai.edge.gallery/files
COOL=${COOL:-42}
cool() {
  i=0
  while [ $(($(cat /sys/class/thermal/thermal_zone0/temp)/1000)) -ge $COOL ] && [ $i -lt 72 ]; do sleep 5; i=$((i+1)); done
  echo "cooled to $(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C after $((i*5)) s"
}
run() {  # model tag [env...]
  for L in cmn_hans_cn en_us; do
    [ -f asr_$2_$L.done ] && { echo "skip $2 $L (done)"; continue; }
    cool
    env $3 sh phone_asr_eval.sh "$1" $2 $L cpu 100
  done
}
run $G/Gemma_3n_E2B_it/20260218/gemma-3n-E2B-it-int4.litertlm gemma3n_e2b FORCE_SAMPLER=1
run "$(ls $G/Gemma_4_E4B_it/*/gemma-4-E4B-it.litertlm | head -1)" gemma4_e4b FORCE_SAMPLER=1
# MOSS-TD timing rerun under the same conditions (the first run overlapped the Gemma downloads)
run MOSS-TD-Edge_q8.litertlm mossv2b
echo ALL DONE; touch matrix.done
