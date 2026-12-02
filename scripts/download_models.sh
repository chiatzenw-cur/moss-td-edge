#!/usr/bin/env bash
# Download pinned model artifacts. Weights are never committed to git.
#   scripts/download_models.sh            # LiteRT CPU set (INT8 enc/emb + INT4 dec), ~700 MB
#   scripts/download_models.sh reference  # + original PyTorch checkpoint (needs `hf` CLI)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

LITERT_REPO="Luigi/moss-transcribe-diarize-litert"
LITERT_REV="d900e517b55df287b74534af6e44f65ec635e48f"   # pinned 2026-12-01
LITERT_DIR="$ROOT/models/litert"

LITERT_FILES=(
  moss_td_encoder_q8.tflite
  moss_td_embedder_q8.tflite
  moss_td_decoder_v2_q4b32_ekv2560.tflite
  tokenizer/added_tokens.json
  tokenizer/merges.txt
  tokenizer/preprocessor_config.json
  tokenizer/special_tokens_map.json
  tokenizer/tokenizer.json
  tokenizer/tokenizer_config.json
  tokenizer/vocab.json
)

for f in "${LITERT_FILES[@]}"; do
  out="$LITERT_DIR/$f"
  mkdir -p "$(dirname "$out")"
  if [[ -s "$out" ]]; then echo "skip $f"; continue; fi
  echo "get  $f"
  curl -fL --retry 5 -C - -o "$out.part" \
    "https://huggingface.co/$LITERT_REPO/resolve/$LITERT_REV/$f"
  mv "$out.part" "$out"
done

if [[ "${1:-}" == "reference" ]]; then
  hf download OpenMOSS-Team/MOSS-Transcribe-Diarize --local-dir "$ROOT/models/reference"
fi
echo "done -> $LITERT_DIR"
