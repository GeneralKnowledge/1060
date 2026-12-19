#!/bin/bash
# stable-diffusion.cpp for the laptop: pinned commit, CUDA 12.0 + g++-12 for the GTX 1060 (sm_61), CUTLASS off
# (its INT8 GEMM / CuTe attention need Turing+), plus patches/pascal_cuda12_0.py. Builds only sd-cli. Cloud check 2026-12-18: this exact configure
# + build compiles with Ubuntu 24.04's nvidia-cuda-toolkit 12.0.140 (= the laptop's nvcc).
#   SD_SRC (default ~/1060/backends/src/stable-diffusion.cpp), SD_COMMIT, JOBS (4: nvcc ~1-1.5 GB RAM per job)
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SD_SRC=${SD_SRC:-$HOME/1060/backends/src/stable-diffusion.cpp}
SD_COMMIT=${SD_COMMIT:-4aaf34b9868d73d60405e241e1f448428e38f941}
NVCC=${NVCC:-/usr/lib/nvidia-cuda-toolkit/bin/nvcc}; [ -x "$NVCC" ] || NVCC=$(command -v nvcc)
if [ ! -d "$SD_SRC/.git" ]; then
    mkdir -p "$(dirname "$SD_SRC")"
    git clone -q https://github.com/leejet/stable-diffusion.cpp "$SD_SRC"
fi
cd "$SD_SRC"
git fetch -q origin "$SD_COMMIT" 2>/dev/null || git fetch -q origin
git checkout -q -f --detach "$SD_COMMIT"
# only the submodules the build uses (cutlass is off; skipping it saves ~200 MB)
git submodule update --init --recursive $(git config -f .gitmodules --get-regexp path | awk '{print $2}' | grep -v cutlass)
python3 "$HERE/patches/pascal_cuda12_0.py" "$SD_SRC"   # CUDA 12.0 + sm_61 compile fixes
CUDACXX="$NVCC" CUDAHOSTCXX=g++-12 cmake -B build-cuda -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_HOST_COMPILER=g++-12 -DSD_CUDA_CUTLASS_PATH= > build-cuda.cmake.log
nice -n 10 cmake --build build-cuda -j"${JOBS:-4}" --target sd-cli 2>&1 | tail -3
ls -la build-cuda/bin/sd-cli
