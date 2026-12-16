#!/bin/bash
# 27B ternary decode mat-vec, vector-load variant (BONSAI_PTQ1_VEC=1): one bundled laptop run, ~15 min, GPU to itself.
# Thread "Make the 27B practical" (branch claude/project-thread-o1hwaf). Output: ~/k8/out/<UTC>/run.log
#   1. BENCH (~3 min) warm-up, then ptq1_bench on the 27B's matrices: k_ptq1v_r4/_r8 must be BIT-identical to
#                    k_ptq1_r4/_r8, k_ptq1vc2_set per column to k_ptq1_r4; GB/s vs the current default k_ptq1d_r8
#   2. REF  (~2 min) bonsai_pascal 48 ids
#   3. SERVE (~8 min) serve27_check A/B/C alternating default (k_ptq1d_r8) and BONSAI_PTQ1_VEC=1, twice each: ids vs REF,
#                    decode tok/s; then MTP (graft) with VEC=1 (2-column vector kernel): ids vs REF, tok/s
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
GRAFT=${GRAFT:-$HOME/1060/models/Ternary-Bonsai-2-27B-PTQ1_0-MTPgraft-Q8_0.gguf}
[ -f "$MODEL" ] || { echo "no 27B PTQ1_0 GGUF found; set MODEL=..."; exit 1; }
OUT=${OUT:-$HOME/k8/out/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
ts() { date -u +%H:%M:%S; }
echo "[$(ts)] run_vec27: $(cd "$HERE" && git rev-parse --short HEAD 2>/dev/null)"; echo "model: $MODEL"; echo "out: $OUT"
. "$HERE/sysmon.sh"; sysmon_start "$OUT/sysmon.txt"; sysmon_now
. "$HERE/gpu_wait.sh"; gpu_wait
START=$(date +%s)
clk() { nvidia-smi --query-gpu=clocks.sm,clocks.mem,pstate,power.draw,temperature.gpu --format=csv,noheader; }
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -iE 'xid|NVRM' | head -10 || true; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm -lpthread || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm -lpthread || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/ptq1_bench" "$HERE/ptq1_bench.c" -lm || exit 1

echo; echo "===== [$(ts)] 1. BENCH (after a warm-up pass) ====="
NO_GEMM=1 REPS=60 timeout 300 "$HERE/ptq1_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" output.weight > /dev/null 2>&1
echo "clocks: $(clk)"
NO_GEMM=1 timeout 600 "$HERE/ptq1_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" | grep -E "weight|k_ptq1_r4 |k_ptq1_r8 |k_ptq1d_r8|k_ptq1v|c2_set|ALL OK|FAIL"; echo "ptq1_bench exit $?"
echo "clocks: $(clk)"; xid

echo; echo "===== [$(ts)] 2. REF: bonsai_pascal 48 greedy tokens ====="
TOKS=$(cd "$HERE" && python3 -c 'import sys, serve, serve27_check as c; t = serve.Tokenizer(serve.gguf_meta(sys.argv[1])); print(",".join(map(str, t.encode(c.PROMPT, add_bos=False))))' "$MODEL")
timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" 48 1024 > "$OUT/ref.log" 2>&1; echo "bonsai_pascal exit $?"
tr "\r" "\n" < "$OUT/ref.log" | grep -E 'prompt|decode|FAIL|DIE|error|refus'
REF=$(grep generated: "$OUT/ref.log" | sed 's/.*generated: //' | tr ' ' ',')

echo; echo "===== [$(ts)] 3. SERVE: default (k_ptq1d_r8) vs BONSAI_PTQ1_VEC=1, alternating x2; then MTP + VEC ====="
i=0
for cfg in "default:" "vec:BONSAI_PTQ1_VEC=1" "default:" "vec:BONSAI_PTQ1_VEC=1" "mtp_vec:BONSAI_PTQ1_VEC=1 BONSAI_MTP=$GRAFT" "mtp:BONSAI_MTP=$GRAFT"; do
  i=$((i + 1)); name=${cfg%%:*}; envs=${cfg#*:}
  echo "--- [$(ts)] $i $name ($envs)"
  gpu_wait >/dev/null
  env $envs timeout 600 python3 "$HERE/serve27_check.py" "$MODEL" "$HERE/bonsai_kernels.cubin" --ref "$REF" \
      --log "$OUT/serve_${i}_${name}_engine.log" --json "$OUT/serve_${i}_${name}.json" | grep -E "ready in|A  vs|A  host|B  GPU|C  prompt|M  |DIE|failed"
  echo "serve27_check exit $?"; xid
done
sysmon_stop
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; log $OUT/run.log"
