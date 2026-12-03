# Op-level profiles (S23+, CPU, XNNPACK, 4 threads)

Raw output of TFLite `benchmark_model` with `--enable_op_profiling=true`. These are the measurements behind the
diagnosis figures in the main README (`docs/media/diag_*.svg`, drawn by `docs/report/make_readme_figures.py`).

## Draft model, `propose` call (speculative decoding)

| file | graph | per call | top op types |
| --- | --- | --- | --- |
| `draft_propose_before_summary.txt` | first DFlash2 export (2026-12-01) | 212.7 ms | Copy 50.8 ms, Transpose 38.7, F32 batch matmul 31.6, elementwise 31.0, BROADCAST_TO 18.3 |
| `draft_propose_after_raw.log` | head-major cache + GQA folding | 23.6 ms | F32 batch matmul 8.5 ms, dynamic update slice 4.7, Copy 4.5, int8 GEMM 3.8 |

Cause: the attention repeated the 2,048-slot context cache from 8 to 16 heads and concatenated it with the new block,
in every layer, every call. Copy + Transpose + Broadcast were 51% of the time and did no math. Fix: store the cache
head-major, fold the 2 query heads per KV head into rows, score context and block separately and concatenate only the
scores. Command: `benchmarks/phone_draft_profile.sh`, summary: `benchmarks/phone_prof_summary.sh <log> propose`.
(The first raw log was overwritten on the phone by the second run; the summary was printed at the time.)

## Audio encoder in the `.litertlm`, one 30 s window (re-run 2026-12-03, same phone, same binary)

```
./bm --graph=moss_td_lm_audio_encoder_<variant>.tflite --signature_to_run_for=encode \
     --num_threads=4 --num_runs=3 --warmup_runs=1 --enable_op_profiling=true
```

| file | variant | per call | XNNPACK partitions | memory at load | top op types |
| --- | --- | --- | --- | --- | --- |
| `encoder_w8.log` | v1: weight-only int8, erf GELU | 12.2 s | 61 | 2.94 GB | F32 GEMM 8.06 s (66%), F32 batch matmul 1.84, elementwise 1.00, EXP 0.50 + SIGN 0.06 (reference kernels) |
| `encoder_w8_delegable.log` | GELU rebuilt from delegable ops | 11.0 s | 9 | 2.89 GB | F32 GEMM 7.60 s (69%), F32 batch matmul 1.88, elementwise 0.82 |
| `encoder_q8_delegable.log` | v2: float front end + dynamic int8 | 4.6 s | 11 | 0.81 GB | F32 batch matmul 1.82 s (40%), int8 GEMM 1.22, elementwise 0.82 |

Op profiling adds about 10%: without it the encoder takes 10.9 s (v1) and 3.9-4.1 s (v2).

What the profile showed:
1. **The int8 weights were running as float32 GEMM.** Weight-only int8 is unpacked to float by XNNPACK at load, so it
   is float speed (`Fully Connected (NC, F32) GEMM`) and float memory (2.94 GB at load, which is also why v1 needed
   3.25 GB in Gallery and v2 1.69 GB).
2. **The erf-based GELU left 26 EXP and 26 SIGN ops on TFLite's slow reference kernels** and split the graph into
   61 XNNPACK partitions. Rebuilding GELU from delegable ops (exact to 4.6e-7) took it to 9 partitions, but saved only
   ~1 s: the float GEMM was the real cost.
3. **Dynamic int8 had been rejected for accuracy** (feature cosine 0.95-0.97). The reason was the converter folding
   `n * 0.0`, which turned the DFT kernel and mel filterbank into int8 constants. Keeping the front end in float
   (`relu(-n)` cannot be folded) brought cosine to 0.998-0.999, and the int8 GEMM path (`QP8, QC8W`) took the dense
   layers from 8.06 s to 1.22 s.
4. What is left: the attention batch matmul in float32 (40%), the next target.
