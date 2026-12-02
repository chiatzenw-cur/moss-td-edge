#!/system/bin/sh
# Op-level profile of the DFlash2 draft `propose` signature on device (benchmark_model, XNNPACK, 4 threads).
#   adb shell sh /data/local/tmp/moss/phone_draft_profile.sh [model]
cd /data/local/tmp/moss
M=${1:-moss_td_dflash2_q8_ekv2048.tflite}
KV=2048
# positional order = forward() argument order: ctx_aux, ctx_pos, kv (k0,v0..k4,v4), anchor_embed, blk_pos, mask
L="ctx_aux,ctx_pos"
SH="1,8,3072:8"
i=0
# draft cache is head-major (transposed layout): K (1,8,T,128) BNTH, V (1,8,128,T) BNHT
while [ $i -lt 5 ]; do L="$L,kv_cache_k_$i,kv_cache_v_$i"; SH="$SH:1,8,$KV,128:1,8,128,$KV"; i=$((i+1)); done
L="$L,anchor_embed,blk_pos,mask"
SH="$SH:1,1,1024:8:1,1,8,$((KV+8))"
./bm --graph=$M --signature_to_run_for=propose --input_layer=$L --input_layer_shape=$SH \
  --input_layer_value_range=ctx_pos,0,1000:blk_pos,1010,1030 \
  --num_threads=4 --use_xnnpack=true --num_runs=20 --warmup_runs=3 \
  --enable_op_profiling=true --max_profiling_buffer_entries=20000 > draft_prof_raw.log 2>&1
echo "bm exit=$? ; last raw lines:"; grep -vE "^VERBOSE|Replacing" draft_prof_raw.log | tail -4
grep -vE "^VERBOSE|Replacing" draft_prof_raw.log \
  | sed -n '/Inference timings/,$p' | head -${2:-70}
