#!/usr/bin/env bash
# Build the front-end tool and check the C++ Kaldi fbank / speaker embedding against the torchaudio reference.
set -euo pipefail
cd "$(dirname "$0")/../.."
g++ -O2 -std=c++17 -o build/host/frontend_tool runtime/frontend/frontend_tool.cc
build/host/frontend_tool spkfb third_party/litert-moss/litert/samples/asr/moss_td/space/examples/jfk.wav \
  models/frontend build/host/spkref/cpp_fbank.f32
/root/venvs/moss/bin/python runtime/frontend/spk_parity.py build/host/spkref/cpp_fbank.f32 build/host/spkref
