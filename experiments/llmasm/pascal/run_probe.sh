#!/bin/sh
# Step 1 Pascal smoke test: build the sm_61 kernel with the laptop's CUDA 12.0 ptxas
# and the raw-driver probe, then launch it once. No sudo, nothing persists.
set -e
cd "$(dirname "$0")"
PTXAS=${PTXAS:-/usr/lib/nvidia-cuda-toolkit/bin/ptxas}
[ -x "$PTXAS" ] || PTXAS=$(command -v ptxas)
"$PTXAS" -arch=sm_61 smoke.ptx -o smoke.cubin
gcc -O1 -Wall -o probe probe.c
nvidia-smi --query-gpu=name,driver_version,memory.used,utilization.gpu --format=csv
./probe smoke.cubin "${1:-0}"
