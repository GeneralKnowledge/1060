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
