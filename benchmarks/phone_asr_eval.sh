#!/system/bin/sh
# FLEURS subset through the stock LiteRT-LM runtime (C API driver), one fresh conversation per clip.
#   adb shell "cd /data/local/tmp/vv && nohup sh phone_asr_eval.sh MODEL.litertlm TAG LANG [cpu|gpu] [N] > eval_TAG_LANG.out 2>&1 &"
# Writes asr_<TAG>_<LANG>.jsonl (per-clip latency + response) and asr_<TAG>_<LANG>.stats; touches .done when finished.
# PROMPT env: text item sent after the audio (Gemma needs an instruction; MOSS-TD's template ignores it).
cd /data/local/tmp/vv
chmod +x litertlm_audio_bench
M=$1; TAG=$2; L=$3; B=${4:-cpu}; N=${5:-100}
head -n $N fleurs/$L/list_phone.txt > list_${TAG}_$L.txt
P=${PROMPT:-Transcribe this audio verbatim. Output only the transcription.}
echo "start $(date +%T) soc=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C model=$M lang=$L backend=$B n=$N"
./litertlm_audio_bench --model "$M" --backend $B --threads 4 --max-tokens ${MAXTOK:-1024} --max-output 256 \
  --independent --prompt "$P" --jsonl asr_${TAG}_${L}.jsonl --list list_${TAG}_$L.txt \
  > asr_${TAG}_${L}.stats 2> asr_${TAG}_${L}.log
echo "exit=$? end $(date +%T) soc=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C"
grep -E "STATS|\[init\]" asr_${TAG}_${L}.stats asr_${TAG}_${L}.log | cut -c1-250
touch asr_${TAG}_${L}.done
