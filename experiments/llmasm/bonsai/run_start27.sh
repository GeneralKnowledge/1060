#!/bin/bash
# 27B: the ffn_gate bench anomaly + warm start-up. One bundled laptop run, ~15 min, no sudo, GPU to itself.
# Thread "Make the 27B practical" (branch claude/project-thread-o1hwaf). Output: ~/k7/out/<UTC>/run.log
#   1. GATE (~2 min) ptq1_bench on ffn_up / ffn_gate of layers 0 and 10, up FIRST this time (last run: gate 30 GB/s vs up
#                    100 at the same shape, gate benched 4th of the cold set), then the same list again (warm), with
#                    nvidia-smi clocks before each: real (data-dependent, should be impossible) or clock warm-up?
#   2. REF  (~2 min) bonsai_pascal 48 ids
#   3. START (~8 min) bonsai_serve start-up phases ([serve] startup line) + ids, alternating default and
#                    BONSAI_UPLOAD_PIPE=1 (double-buffered weight upload, no extra VRAM) twice each; then serve.py
#                    start -> /health like the table (default vs pipe)
#   4. PROF (~3 min) BONSAI_SV_PROFILE=1: per-kernel GPU time of the 27B decode and prefill passes (k_ptq1d_r8 GB/s
#                    in the server, which fuses gate+up into one matrix)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
[ -f "$MODEL" ] || { echo "no 27B PTQ1_0 GGUF found; set MODEL=..."; exit 1; }
OUT=${OUT:-$HOME/k7/out/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
ts() { date -u +%H:%M:%S; }
echo "[$(ts)] run_start27: $(cd "$HERE" && git rev-parse --short HEAD 2>/dev/null)"; echo "model: $MODEL"; echo "out: $OUT"
. "$HERE/sysmon.sh"; sysmon_start "$OUT/sysmon.txt"; sysmon_now
. "$HERE/gpu_wait.sh"; gpu_wait
START=$(date +%s)
clk() { nvidia-smi --query-gpu=clocks.sm,clocks.mem,pstate,power.draw,temperature.gpu --format=csv,noheader; }
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -iE 'xid|NVRM' | head -10 || true; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm -lpthread || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm -lpthread || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/ptq1_bench" "$HERE/ptq1_bench.c" -lm || exit 1

echo; echo "===== [$(ts)] 1. GATE: ffn_up vs ffn_gate (up first), twice ====="
for pass in cold warm; do
  echo "--- $pass, clocks before: $(clk)"
  NO_GEMM=1 timeout 300 "$HERE/ptq1_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" blk.0.ffn_up.weight blk.0.ffn_gate.weight blk.10.ffn_up.weight blk.10.ffn_gate.weight \
    | grep -E "weight|k_ptq1_r4 |k_ptq1d_r8|k_ptq1c2|ALL OK|FAIL"; echo "ptq1_bench exit $?"
done
echo "clocks after: $(clk)"; xid

echo; echo "===== [$(ts)] 2. REF: bonsai_pascal 48 greedy tokens ====="
TOKS=$(cd "$HERE" && python3 -c 'import sys, serve, serve27_check as c; t = serve.Tokenizer(serve.gguf_meta(sys.argv[1])); print(",".join(map(str, t.encode(c.PROMPT, add_bos=False))))' "$MODEL")
timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" 48 1024 > "$OUT/ref.log" 2>&1; echo "bonsai_pascal exit $?"
tr "\r" "\n" < "$OUT/ref.log" | grep -E 'prompt|decode|FAIL|DIE|error|refus'
REF=$(grep generated: "$OUT/ref.log" | sed 's/.*generated: //' | tr ' ' ',')

echo; echo "===== [$(ts)] 3. START: engine start-up phases, default vs BONSAI_UPLOAD_PIPE=1 (x2) ====="
i=0
for cfg in "default:" "pipe:BONSAI_UPLOAD_PIPE=1" "default:" "pipe:BONSAI_UPLOAD_PIPE=1"; do
  i=$((i + 1)); name=${cfg%%:*}; envs=${cfg#*:}
  echo "--- [$(ts)] $i $name ($envs)"
  gpu_wait >/dev/null
  env $envs timeout 600 python3 "$HERE/serve27_check.py" "$MODEL" "$HERE/bonsai_kernels.cubin" --ref "$REF" --ngen 48 \
      --log "$OUT/start_${i}_${name}_engine.log" --json "$OUT/start_${i}_${name}.json" | grep -E "ready in|startup|upload|A  vs|B  GPU|C  prompt|DIE|failed"
  echo "serve27_check exit $?"; xid
done
echo "--- serve.py start -> /health (what the table measures)"
PORT=8099
for cfg in "default:" "pipe:BONSAI_UPLOAD_PIPE=1"; do
  name=${cfg%%:*}; envs=${cfg#*:}
  gpu_wait >/dev/null
  t0=$(date +%s.%N)
  env $envs python3 "$HERE/serve.py" --model "$MODEL" --profile off --ctx 4096 --port $PORT > "$OUT/servepy_$name.log" 2>&1 & SP=$!
  ok=0; for k in $(seq 1 600); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 0.25; done
  t1=$(date +%s.%N)
  echo "serve.py $name: $([ $ok = 1 ] && echo up || echo FAILED) in $(awk "BEGIN{printf \"%.1f\", $t1 - $t0}") s; $(grep -hE 'startup' "$OUT/servepy_$name.log" | tail -1)"
  pkill -TERM -P $SP 2>/dev/null; kill $SP 2>/dev/null; wait $SP 2>/dev/null
  for k in $(seq 1 30); do pgrep -x bonsai_serve >/dev/null || break; sleep 1; done; sleep 2
done
xid; sysmon_now

echo; echo "===== [$(ts)] 4. PROF: per-kernel decode/prefill profile of the 27B server ====="
gpu_wait >/dev/null
BONSAI_SV_PROFILE=1 timeout 900 python3 "$HERE/serve27_check.py" "$MODEL" "$HERE/bonsai_kernels.cubin" --ref "$REF" --prof \
    --log "$OUT/prof_engine.log" --json "$OUT/prof.json" | grep -vE "^\[check\]    text"; echo "serve27_check exit $?"
xid; sysmon_stop
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; log $OUT/run.log"
