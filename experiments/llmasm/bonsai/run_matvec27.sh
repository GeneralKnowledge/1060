#!/bin/bash
# 27B ternary mat-vec speed-ups (identical output): one bundled laptop run, ~12 min, no sudo, GPU to itself.
# Thread "Make the 27B practical" (branch claude/project-thread-o1hwaf). User 2026-12-07: "a faster ternary mat-vec".
# Output: ~/k6/out/<UTC>/run.log
#   1. BENCH (~2 min) ptq1_bench on the 27B's matrices: k_ptq1_r2/r4/r8 vs k_ptq1d_* (activation staging sized to K
#                    instead of a fixed 26 KB: 3 -> up to 16 CTAs per SM), must be BIT-identical; k_ptq1c2_set (2 columns,
#                    one trit decode: the 27B MTP decode pass) bit-identical per column; GB/s of each
#   2. SERVE (~8 min) serve27_check A/B/C three times: defaults, BONSAI_PTQ1_DYN=1, BONSAI_PTQ1_DYN=1 BONSAI_PTQ1_R=8:
#                    ids vs REF (from the bench stage's bonsai_pascal run) and decode tok/s
# A monitor logs free RAM, battery and AC state every 10 s (synced to disk), so a hard power-off leaves evidence.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
[ -f "$MODEL" ] || { echo "no 27B PTQ1_0 GGUF found; set MODEL=..."; exit 1; }
OUT=${OUT:-$HOME/k6/out/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
ts() { date -u +%H:%M:%S; }
echo "[$(ts)] run_matvec27: $(cd "$HERE" && git rev-parse --short HEAD 2>/dev/null)"; echo "model: $MODEL"; echo "out: $OUT"
. "$HERE/sysmon.sh"; sysmon_start "$OUT/sysmon.txt"; sysmon_now
nvidia-smi --query-gpu=name,memory.used,memory.total,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader
. "$HERE/gpu_wait.sh"; gpu_wait
START=$(date +%s)
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -iE 'xid|NVRM' | head -10 || true; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm -lpthread || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm -lpthread || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/ptq1_bench" "$HERE/ptq1_bench.c" -lm || exit 1

echo; echo "===== [$(ts)] 1. BENCH: PTQ1_0 mat-vec variants on the 27B's matrices ====="
NO_GEMM=1 timeout 600 "$HERE/ptq1_bench" "$MODEL" "$HERE/bonsai_kernels.cubin"; echo "ptq1_bench exit $?"
xid; sysmon_now

echo; echo "===== [$(ts)] REF: bonsai_pascal 48 greedy tokens ====="
TOKS=$(cd "$HERE" && python3 -c 'import sys, serve, serve27_check as c; t = serve.Tokenizer(serve.gguf_meta(sys.argv[1])); print(",".join(map(str, t.encode(c.PROMPT, add_bos=False))))' "$MODEL")
timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" 48 1024 > "$OUT/ref.log" 2>&1; echo "bonsai_pascal exit $?"
tr "\r" "\n" < "$OUT/ref.log" | grep -E 'prompt|decode|FAIL|DIE|error|refus'
REF=$(grep generated: "$OUT/ref.log" | sed 's/.*generated: //' | tr ' ' ',')

for cfg in "default:" "dyn:BONSAI_PTQ1_DYN=1" "dyn_r8:BONSAI_PTQ1_DYN=1 BONSAI_PTQ1_R=8"; do
  name=${cfg%%:*}; envs=${cfg#*:}
  echo; echo "===== [$(ts)] 2. SERVE $name ($envs) ====="
  gpu_wait
  env $envs timeout 900 python3 "$HERE/serve27_check.py" "$MODEL" "$HERE/bonsai_kernels.cubin" --ref "$REF" \
      --log "$OUT/serve_${name}_engine.log" --json "$OUT/serve_${name}.json"; echo "serve27_check exit $?"
  grep -E 'DIE|error|refus|fault' "$OUT/serve_${name}_engine.log" | head -5
  xid; sysmon_now
done
sysmon_stop
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; log $OUT/run.log"
