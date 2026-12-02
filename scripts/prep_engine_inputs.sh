#!/usr/bin/env bash
# Host-side front end for the C++ engine (until the native front end exists):
#   scripts/prep_engine_inputs.sh <wav> <tag>   -> data/engine_inputs/<tag>_{mel,lens,ids}.bin
#   scripts/prep_engine_inputs.sh --decode <tokens.bin>   -> prints transcript
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOK="${MODELS:-$ROOT/models/litert}/tokenizer"
source ~/venvs/moss/bin/activate
OUT="$ROOT/data/engine_inputs"; mkdir -p "$OUT"
if [[ "$1" == "--decode" ]]; then
  TB="$(realpath "$2")"
  cd "$ROOT/third_party/litert-moss/litert/samples/asr"
  python -m moss_td.prep_engine_inputs --prefix unused --checkpoint "$TOK" --decode-tokens "$TB"
else
  WAV="$(realpath "$1")"
  cd "$ROOT/third_party/litert-moss/litert/samples/asr"
  python -m moss_td.prep_engine_inputs --wav "$WAV" --prefix "$OUT/$2" --checkpoint "$TOK"
fi
