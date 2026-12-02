#!/usr/bin/env bash
# Cross-compile moss_td_engine for arm64 Android against the prebuilt LiteRT 2.1.6 AAR.
#   bash runtime/engine/build_android.sh     (Git Bash on Windows; NDK r29 under tools/)
# Output: build/android-arm64/moss_td_engine (+ copies libLiteRt.so next to it)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
NDK="${NDK:-$(ls -d "$ROOT"/tools/android-ndk-* | tail -1)}"
API=31
HOST_TAG=windows-x86_64; [[ "$(uname -s)" == Linux ]] && HOST_TAG=linux-x86_64
CXX="$NDK/toolchains/llvm/prebuilt/$HOST_TAG/bin/clang++"
[[ -x "$CXX" || -f "$CXX.exe" ]] || CXX="$CXX.exe"
LITERT_SO_DIR="$ROOT/tools/litert_aar/litert-2.1.6/jni/arm64-v8a"   # from com.google.ai.edge.litert:litert:2.1.6
LITERT_INC="$ROOT/third_party/litert-moss"                          # C API headers (litert/c/*.h)
OUT="$ROOT/build/android-arm64"
mkdir -p "$OUT"
# build_config.h is Bazel-generated; the default (gpu+npu) variant defines nothing.
GEN="$ROOT/build/gen"; mkdir -p "$GEN/litert/build_common"
cp "$LITERT_INC/litert/build_common/config/build_config_gpu_npu.h" "$GEN/litert/build_common/build_config.h"

"$CXX" --target=aarch64-linux-android$API -std=c++17 -O2 \
  -I"$GEN" -I"$LITERT_INC" \
  "$ROOT/runtime/engine/moss_td_engine.cc" \
  -L"$LITERT_SO_DIR" -lLiteRt \
  -Wl,-rpath,'$ORIGIN' -static-libstdc++ \
  -o "$OUT/moss_td_engine"
cp "$LITERT_SO_DIR/libLiteRt.so" "$OUT/"
ls -la "$OUT"
