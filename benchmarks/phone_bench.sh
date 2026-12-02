#!/system/bin/sh
# Per-signature latency + peak memory on device (LiteRT benchmark_model, CPU/XNNPACK).
# Adapted from litert-moss phone_bench.sh. Run on the phone:
#   adb push benchmarks/phone_bench.sh /data/local/tmp/moss/ && adb shell sh /data/local/tmp/moss/phone_bench.sh [threads] [which]
# which: all | enc | emb | dec | p128 | p1024
# Expects in /data/local/tmp/moss: bm (android_aarch64_benchmark_model) + the three .tflite files.
cd /data/local/tmp/moss
T=${1:-4}
WHICH=${2:-all}
ENC=moss_td_encoder_q8.tflite
EMB=moss_td_embedder_q8.tflite
DEC=moss_td_decoder_v2_q4b32_ekv2560.tflite
KV=2560
COMMON="--num_threads=$T --use_xnnpack=${XNN:-true} --report_peak_memory_footprint=true"
F='Inference timings|Peak memory footprint|Memory footprint delta|Segmentation|FATAL|ERROR'

# benchmark_model fills inputs randomly; input_pos must stay inside the KV cache
# (random ints segfault the scatter), and once one input is declared all 59 must be.
dec_inputs() {  # $1 = sequence length of the signature
  S=$1; L="input_embeds,input_pos,mask"; SH="1,$S,1024:$S:1,1,$S,$KV"
  i=0
  while [ $i -lt 28 ]; do
    L="$L,kv_cache_k_$i,kv_cache_v_$i"; SH="$SH:1,$KV,8,128:1,$KV,8,128"; i=$((i+1))
  done
  echo "--input_layer=$L --input_layer_shape=$SH --input_layer_value_range=input_pos,0,$((KV-S-1))"
}

run() { echo "=== $1 (threads=$T) ==="; shift; ./bm "$@" $COMMON 2>&1 | grep -E "$F"; }

case $WHICH in all|enc)  run "encoder 30s chunk" --graph=$ENC --num_runs=5 --warmup_runs=1;; esac
case $WHICH in all|emb)  run "embedder logits" --graph=$EMB --signature_to_run_for=logits --num_runs=30;; esac
case $WHICH in all|dec)  run "decoder decode" --graph=$DEC --signature_to_run_for=decode $(dec_inputs 1) --num_runs=30 --warmup_runs=3;; esac
case $WHICH in all|p128) run "decoder prefill_128" --graph=$DEC --signature_to_run_for=prefill_128 $(dec_inputs 128) --num_runs=3 --warmup_runs=1;; esac
case $WHICH in all|p1024) run "decoder prefill_1024" --graph=$DEC --signature_to_run_for=prefill_1024 $(dec_inputs 1024) --num_runs=2 --warmup_runs=1;; esac
