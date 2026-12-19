#!/bin/bash
# Rebuild nnue_kernels.cubin (sm_61, GTX 1060) and nnue_kernels_sm75.cubin (sm_75, T4) with the Bonsai
# engine's NVRTC builder (no CUDA toolkit): pip install "nvidia-cuda-nvrtc-cu12==12.6.*"
#   LLMASM=<1060 checkout>/experiments/llmasm ./build_cubins.sh      (then: git diff --stat *.cubin)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${LLMASM:?set LLMASM to experiments/llmasm of an engine checkout (gkdu7e line)}"
T=$(mktemp -d)
cp "$HERE/nnue_kernels.cu" "$HERE/nnue_body.h" "$T/"
for arch in sm_61 sm_75; do
  (cd "$T" && ARCH=$arch python3 "$LLMASM/pascal/build_cubin.py" nnue_kernels.cu -default-device -std=c++17 -I. >/dev/null)
  [ $arch = sm_61 ] && cp "$T/nnue_kernels.cubin" "$HERE/nnue_kernels.cubin" || cp "$T/nnue_kernels.cubin" "$HERE/nnue_kernels_sm75.cubin"
done
rm -rf "$T"
sha256sum "$HERE"/nnue_kernels*.cubin
