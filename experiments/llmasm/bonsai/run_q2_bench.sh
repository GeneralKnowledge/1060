#!/bin/bash
# Q2_0 mat-vec unit test + GB/s on the 1060 (no CUDA), real Bonsai tensors. About 30 s. No sudo.
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw --format=csv,noheader
if [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && [ -z "$FORCE" ]; then
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  echo "GPU busy (see above); rerun with FORCE=1 if that is fine"; exit 1; fi
gcc -O2 -Wall -Wno-unused-function -o "$HERE/q2_bench" "$HERE/q2_bench.c" -lm || exit 1
START=$(date +%s)
echo "model: $MODEL"
timeout 300 "$HERE/q2_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" "$@"
RC=$?
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
[ $RC = 0 ] || echo "q2_bench failed (exit $RC; 124 = timeout)"
exit $RC
