#!/bin/bash
# Builds the test networks and the benchmark, then runs both networks. Needs Xcode and uv (https://docs.astral.sh/uv/).
set -euo pipefail
cd "$(dirname "$0")"
[[ -d models/attention.mlpackage ]] || uv run models.py
xcrun clang++ -std=c++20 -O2 -fobjc-arc -mmacosx-version-min=15.0 bench.mm -o bench \
    -framework Foundation -framework Metal -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph \
    -framework CoreML -framework CoreVideo -framework IOSurface
for model in ${MODELS:-conv attention}; do ./bench "models/$model.mlpackage" "$@"; echo; done
