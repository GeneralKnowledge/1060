#!/bin/bash
# PTQ1_0 mat-vec unit test + GB/s on the 1060 (no CUDA), real Bonsai-27B PTQ1_0 tensors. About a minute. No sudo.
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | head -1)}
[ -f "$MODEL" ] || { echo "no 27B PTQ1_0 GGUF found; set MODEL=..."; exit 1; }
nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw --format=csv,noheader
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/ptq1_bench" "$HERE/ptq1_bench.c" -lm || exit 1
START=$(date +%s)
echo "model: $MODEL"
timeout 600 "$HERE/ptq1_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" "$@"
RC=$?
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
[ $RC = 0 ] || echo "ptq1_bench failed (exit $RC; 124 = timeout)"
exit $RC
