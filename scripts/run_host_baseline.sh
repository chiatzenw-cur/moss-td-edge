#!/usr/bin/env bash
# Phase 0 host baseline: run the upstream LiteRT port's runner on a wav and log
# wall time + peak RSS. Run inside WSL after scripts/setup_wsl_env.sh.
#   scripts/run_host_baseline.sh <wav_16k_mono> [tag] [engine: interpreter|compiled]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WAV="$(realpath "$1")"; TAG="${2:-$(basename "$WAV" .wav)}"; ENGINE="${3:-compiled}"
M="${MODELS:-$ROOT/models/litert}"
OUT="$ROOT/benchmarks/results/host"
mkdir -p "$OUT"
source ~/venvs/moss/bin/activate
cd "$ROOT/third_party/litert-moss/litert/samples/asr"   # runner is `python -m moss_td.runner`

/usr/bin/time -v python -m moss_td.runner \
  --wav "$WAV" \
  --encoder  "$M/moss_td_encoder_q8.tflite" \
  --embedder "$M/moss_td_embedder_q8.tflite" \
  --decoder  "$M/moss_td_decoder_v2_q4b32_ekv2560.tflite" \
  --checkpoint "$M/tokenizer" \
  --threads "${THREADS:-$(nproc)}" --engine "$ENGINE" --free-encoder --progress \
  --out "$OUT/${TAG}_${ENGINE}_q8enc_q4dec.txt" \
  2> >(tee "$OUT/${TAG}_${ENGINE}_q8enc_q4dec.log" >&2)

grep -E "Elapsed|Maximum resident" "$OUT/${TAG}_${ENGINE}_q8enc_q4dec.log"
