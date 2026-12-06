#!/bin/sh
# Try compute-object binding variants one process at a time; stop at the first full PASS.
# Each failing variant costs one recoverable Xid 13 on the probe's own channel.
cd "$(dirname "$0")"
PTXAS=${PTXAS:-/usr/lib/nvidia-cuda-toolkit/bin/ptxas}
[ -x "$PTXAS" ] || PTXAS=$(command -v ptxas)
"$PTXAS" -arch=sm_61 smoke.ptx -o smoke.cubin && gcc -O1 -Wall -o probe probe.c || exit 1
for v in "none 1" "sync 1" "async 0" "none 0" "async 2" "async 3" "async 4"; do
  set -- $v
  echo "=== PROBE_CTXSHARE=$1 PROBE_SUBCH=$2"
  PROBE_CTXSHARE=$1 PROBE_SUBCH=$2 timeout 20 ./probe smoke.cubin > run.log 2>&1
  grep -E 'variant|context share|semaphore|init |kernel done|out\[|RESULT|FAIL' run.log
  grep -q 'RESULT: PASS' run.log && break
  sleep 1
done
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
