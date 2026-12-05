#!/bin/bash
# K2 on Kaggle: build the sm_75 kernels with the box's ptxas and launch them through raw RM ioctls.
LOG=/kaggle/working/turing.log; [ -d /kaggle/working ] || LOG=turing.log
exec > >(tee "$LOG") 2>&1
nvidia-smi --query-gpu=index,name,driver_version --format=csv,noheader
PTXAS=$(command -v ptxas || echo /usr/local/cuda/bin/ptxas); "$PTXAS" --version | tail -1
"$PTXAS" -arch=sm_75 smoke.ptx -o smoke.cubin && "$PTXAS" -arch=sm_75 ids.ptx -o ids.cubin || { echo "ptxas failed"; exit 1; }
gcc -O1 -Wall -o tprobe tprobe.c || exit 1
run() { echo "== variant: $*"; env "$@" ./tprobe smoke.cubin ids.cubin 0; rc=$?; echo "== exit $rc"; return $rc; }
# default (async subcontext + client USERD, the tinygrad/llm.asm Ampere way), then fallbacks
run TNV_CTXSHARE=async TNV_USERD=client || run TNV_CTXSHARE=none TNV_USERD=client || run TNV_CTXSHARE=none TNV_USERD=rm || run TNV_CTXSHARE=sync TNV_USERD=rm
RC=$?
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader
exit $RC
