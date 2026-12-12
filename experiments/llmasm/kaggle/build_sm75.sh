#!/bin/bash
# Rebuild the sm_75 cubins from ../pascal's and ../bonsai's CUDA sources with NVRTC (pip, no toolkit), like build_cubin.py does for sm_61.
#   pip install nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12
set -e
cd "$(dirname "$0")"
INC=$(python3 -c 'import nvidia.cuda_runtime as m, os; print(os.path.join(list(m.__path__)[0], "include"))')
T=$(mktemp -d)
for f in qwen3_kernels test_kernels bonsai_kernels; do
  if [ -f ../pascal/$f.cu ]; then cp ../pascal/$f.cu "$T/"; else cp ../bonsai/$f.cu "$T/"; fi
  ARCH=sm_75 python3 ../pascal/build_cubin.py "$T/$f.cu" --use_fast_math -default-device -std=c++17 -I"$INC" -I"$PWD/../bonsai" -I"$PWD/../pascal"
  cp "$T/$f.cubin" ${f}_sm75.cubin
done
rm -rf "$T"
# build stamp, recorded in the Kaggle v5 manifest: compiler version + the sources each cubin came from
{ echo "built_utc=$(date -u +%FT%TZ)"
  echo "nvrtc=$(python3 -c 'import importlib.metadata as m; print(m.version("nvidia-cuda-nvrtc-cu12"))' 2>/dev/null || echo unknown)"
  for f in ../pascal/qwen3_kernels.cu ../pascal/test_kernels.cu ../bonsai/bonsai_kernels.cu ../bonsai/*.cuh ../pascal/*.cuh; do
    [ -f "$f" ] && echo "src $(sha256sum "$f" | cut -c1-16) ${f#../}"; done
  for f in *_sm75.cubin; do echo "cubin $(sha256sum "$f" | cut -c1-16) kaggle/$f"; done; } > cubin_sm75.stamp
