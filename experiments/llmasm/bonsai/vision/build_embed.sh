#!/bin/bash
# Builds mmproj_embed (the image encoder for serve.py --mmproj) against a pinned llama.cpp: the mtmd helper API
# changes between releases. CPU build by default (the vision tower then needs no VRAM); CUDA=1 adds the CUDA
# backend for serve.py --vision-gpu (much longer build, needs nvcc).
#   LLAMA_SRC (default ~/1060/backends/src/llama.cpp-vision): checkout to use / create (fetches the pinned commit
#   only, ~250 MB on disk); JOBS (default 4)
set -eo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PIN=08c00f2becc85024ef5cb4d705e402bf9a65b0a0   # 2026-12-15, cloud-tested: Q2_0 + mmproj-Q8_0 prompt layout = llama-server's (321 tokens)
SRC=${LLAMA_SRC:-$HOME/1060/backends/src/llama.cpp-vision}; JOBS=${JOBS:-4}
if [ ! -d "$SRC/.git" ]; then
    mkdir -p "$SRC"; git -C "$SRC" init -q; git -C "$SRC" remote add origin https://github.com/ggml-org/llama.cpp
fi
if [ "$(git -C "$SRC" rev-parse HEAD 2>/dev/null)" != "$PIN" ]; then
    git -C "$SRC" fetch -q --depth 1 origin "$PIN"; git -C "$SRC" checkout -q --detach FETCH_HEAD
fi
B="$SRC/build${CUDA:+-cuda}"
cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF ${CUDA:+-DGGML_CUDA=ON} > "$B.cmake.log" 2>&1 || { tail -20 "$B.cmake.log"; exit 1; }
cmake --build "$B" -j "$JOBS" --target mtmd llama > "$B.build.log" 2>&1 || { tail -30 "$B.build.log"; exit 1; }
LIB=$(dirname "$(find "$B" -name 'libmtmd.so' | head -1)")
g++ -O2 -std=c++17 -Wall -o "$HERE/mmproj_embed${CUDA:+_cuda}" "$HERE/mmproj_embed.cpp" -I"$SRC/include" -I"$SRC/ggml/include" -I"$SRC/tools/mtmd" \
    -L"$LIB" -lmtmd -lllama -lggml -lggml-base -Wl,-rpath,"$LIB"
echo "built $HERE/mmproj_embed${CUDA:+_cuda} (llama.cpp $PIN, libs in $LIB)"
