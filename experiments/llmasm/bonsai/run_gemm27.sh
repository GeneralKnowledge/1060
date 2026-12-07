#!/bin/bash
# 27B prefill GEMM redesign (identical output): one bundled laptop run, ~15 min, GPU to itself.
# Thread "Make the 27B practical" (branch claude/project-thread-o1hwaf), user 2026-12-07 "redesign the prefill GEMM".
# Output: ~/k9/out/<UTC>/run.log
#   1. BENCH (~4 min) warm-up, then ptq1_bench GEMM section on the 27B's matrices: k_ptq1gk16r1w4 / k_ptq1gk16r2w4
#                    (sub-block-outer, 1 or 2 rows per lane) must match k_ptq1g16w4 BIT for bit at T = 16 and 5; us + tok/s-equiv
#   2. REF  (~2 min) bonsai_pascal 48 ids
#   3. SERVE (~8 min) serve27_check (ids vs REF, TTFT) + a ~3K-token prompt (prompt tok/s) for the default GEMM and
#                    BONSAI_PF_PTQ1G=k_ptq1gk16r1w4 / k_ptq1gk16r2w4
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
[ -f "$MODEL" ] || { echo "no 27B PTQ1_0 GGUF found; set MODEL=..."; exit 1; }
OUT=${OUT:-$HOME/k9/out/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
ts() { date -u +%H:%M:%S; }
echo "[$(ts)] run_gemm27: $(cd "$HERE" && git rev-parse --short HEAD 2>/dev/null)"; echo "model: $MODEL"; echo "out: $OUT"
. "$HERE/sysmon.sh"; sysmon_start "$OUT/sysmon.txt"; sysmon_now
. "$HERE/gpu_wait.sh"; gpu_wait
START=$(date +%s)
clk() { nvidia-smi --query-gpu=clocks.sm,clocks.mem,pstate,power.draw,temperature.gpu --format=csv,noheader; }
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -iE 'xid|NVRM' | head -10 || true; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm -lpthread || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm -lpthread || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/ptq1_bench" "$HERE/ptq1_bench.c" -lm || exit 1

echo; echo "===== [$(ts)] 1. BENCH: prefill GEMM variants (after a warm-up) ====="
NO_GEMM=1 REPS=60 timeout 300 "$HERE/ptq1_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" output.weight > /dev/null 2>&1
echo "clocks: $(clk)"
timeout 900 "$HERE/ptq1_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" blk.0.attn_qkv.weight blk.0.ssm_out.weight blk.0.ffn_gate.weight \
    blk.0.ffn_down.weight blk.3.attn_q.weight blk.3.attn_output.weight | grep -E "weight|k_ptq1g|differ|ALL OK|FAIL"; echo "ptq1_bench exit $?"
echo "clocks: $(clk)"; xid

echo; echo "===== [$(ts)] 2. REF: bonsai_pascal 48 greedy tokens ====="
TOKS=$(cd "$HERE" && python3 -c 'import sys, serve, serve27_check as c; t = serve.Tokenizer(serve.gguf_meta(sys.argv[1])); print(",".join(map(str, t.encode(c.PROMPT, add_bos=False))))' "$MODEL")
timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" 48 1024 > "$OUT/ref.log" 2>&1; echo "bonsai_pascal exit $?"
tr "\r" "\n" < "$OUT/ref.log" | grep -E 'prompt|decode|FAIL|DIE|error|refus'
REF=$(grep generated: "$OUT/ref.log" | sed 's/.*generated: //' | tr ' ' ',')

echo; echo "===== [$(ts)] 3. SERVE: default GEMM vs k_ptq1gk16r1w4 vs k_ptq1gk16r2w4 (ids + TTFT, 3K prompt) ====="
i=0
for cfg in "default:" "gk_r1:BONSAI_PF_PTQ1G=k_ptq1gk16r1w4" "gk_r2:BONSAI_PF_PTQ1G=k_ptq1gk16r2w4" "default:"; do
  i=$((i + 1)); name=${cfg%%:*}; envs=${cfg#*:}
  echo "--- [$(ts)] $i $name ($envs)"
  gpu_wait >/dev/null
  env $envs timeout 900 python3 "$HERE/serve27_check.py" "$MODEL" "$HERE/bonsai_kernels.cubin" --ref "$REF" --long 3000 \
      --log "$OUT/serve_${i}_${name}_engine.log" --json "$OUT/serve_${i}_${name}.json" | grep -E "ready in|A  vs|B  GPU|C  prompt|D  long|DIE|failed"
  echo "serve27_check exit $?"; xid
done
sysmon_stop
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; log $OUT/run.log"
