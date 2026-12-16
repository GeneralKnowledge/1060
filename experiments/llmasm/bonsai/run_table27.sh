#!/bin/bash
# 27B: old best vs new best, measured the same way (table_bench.py, client side), one bundled laptop run, ~20 min.
# Thread "Make the 27B practical" for the low-bit thread's table (user 2026-12-07: "new Best Current vs old Best Current").
#   fork-e6   PrismML fork llama-server, stock build, E6 settings: -ngl 62 -fa 1 -ctk q8_0 -ctv q8_0 -ub 128 -c 4096 -np 1
#   fork-k1   the same flags on the K1 build (our Pascal PTQ1_0 mat-vec patch), if present (old best: ~10.5-10.8 tok/s)
#   ours-27b  serve.py + bonsai_serve, 27B fully on the GPU (one-slot state, fp16 KV, GPU repack), ctx 4096 like the fork
# Per round (ROUNDS=2, order rotated): decode = the 4 chat prompts, greedy, thinking off, GEN=128 tokens; TTFT = one
# fresh ~3K-token prompt (TTFT_TOKENS). Server start-up time is logged (warm or cold page cache: see the cached %).
# Out: table27_runs/<time>/run.log + TABLE.md. Env: MODEL, FORK, FORK_K1, ROUNDS, GEN, TTFT_TOKENS, PORT, ONLY.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin 2>/dev/null | head -1)}
FORK_K1=${FORK_K1:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683-k1/build/bin $HOME/1060/backends/builds/prism-d7b289683-k1/bin 2>/dev/null | head -1)}
ROUNDS=${ROUNDS:-2}; GEN=${GEN:-128}; TT=${TTFT_TOKENS:-3000}; PORT=${PORT:-8099}; URL=http://127.0.0.1:$PORT
OUT="$HERE/table27_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"; J="$OUT/runs.jsonl"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true; }
echo "== run_table27.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
echo "model: $MODEL"; echo "fork: ${FORK:-NOT FOUND}"; echo "fork k1: ${FORK_K1:-not found (row skipped)}"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (no 27B PTQ1_0 GGUF)"; exit 1; }
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.mem,temperature.gpu --format=csv,noheader; free -m | head -2
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
cached() { python3 - "$MODEL" <<'PY'
import ctypes, os, sys
f = sys.argv[1]; n = os.path.getsize(f); fd = os.open(f, os.O_RDONLY); pg = 4096
libc = ctypes.CDLL(None, use_errno=True); libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
a = libc.mmap(None, n, 1, 1, fd, 0)   # PROT_READ, MAP_SHARED
vec = (ctypes.c_ubyte * ((n + pg - 1) // pg))()
if a in (None, ctypes.c_void_p(-1).value) or libc.mincore(ctypes.c_void_p(a), ctypes.c_size_t(n), vec): print("?%"); sys.exit()
print(f"{100.0 * sum(v & 1 for v in vec) / len(vec):.0f}%")
PY
}
SP=
stop() {
  [ -n "$SP" ] && { pkill -TERM -P $SP 2>/dev/null; kill $SP 2>/dev/null; wait $SP 2>/dev/null; SP=; }
  for i in $(seq 1 30); do pgrep -x 'bonsai_serve|llama-server' >/dev/null || break; sleep 1; done; sleep 2
}
trap stop EXIT
up() { for i in $(seq 1 1200); do curl -sf $URL/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 0.5; done; return 1; }
FFLAGS="-ngl 62 -fa 1 -ctk q8_0 -ctv q8_0 -ub 128 -c 4096 -np 1 --jinja --host 127.0.0.1 --port $PORT"
start() {
  local cfg=$1 log="$OUT/server_$1_$(date +%H%M%S).log"
  stop; gpu_wait >/dev/null
  echo "[$(ts)] starting $cfg (27B file $(cached) in the page cache)"
  case $cfg in
    fork-e6) GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$MODEL" $FFLAGS > "$log" 2>&1 & SP=$! ;;
    fork-k1) GGML_NO_BACKTRACE=1 "$FORK_K1/llama-server" -m "$MODEL" $FFLAGS > "$log" 2>&1 & SP=$! ;;
    ours-27b) python3 "$HERE/serve.py" --model "$MODEL" --profile off --ctx 4096 --port $PORT > "$log" 2>&1 & SP=$! ;;
  esac
  local t0=$(date +%s.%N)
  if up; then echo "[$(ts)] $cfg up in $(awk "BEGIN{printf \"%.1f\", $(date +%s.%N) - $t0}") s"; return 0; fi
  echo "[$(ts)] FAIL $cfg did not start:"; tail -8 "$log"; stop; return 1
}
CFGS="fork-e6 fork-k1 ours-27b"
[ -z "$FORK" ] && CFGS=${CFGS/fork-e6/}; [ -z "$FORK_K1" ] && CFGS=${CFGS/fork-k1/}
[ -n "$ONLY" ] && CFGS="$ONLY"
read -ra C <<< "$CFGS"; N=${#C[@]}; FAILS=0
for r in $(seq 1 $ROUNDS); do
  echo; echo "===== [$(ts)] round $r of $ROUNDS"
  for k in $(seq 0 $((N - 1))); do
    cfg=${C[$(( (k + r - 1) % N ))]}
    start $cfg || { FAILS=$((FAILS + 1)); continue; }
    python3 "$HERE/table_bench.py" decode --url $URL --label $cfg --round $r --gen $GEN --out "$J" || FAILS=$((FAILS + 1))
    python3 "$HERE/table_bench.py" ttft --url $URL --label $cfg --round $r --tokens $TT --reps 1 --timeout 900 --model "$MODEL" --out "$J" || FAILS=$((FAILS + 1))
    [ $cfg = ours-27b ] && grep -hE "max_ctx|weights uploaded|upload:|RECONCILIATION|free   " "$OUT"/server_ours-27b_*.log | tail -6
  done
  stop
done
stop
echo; echo "Xid lines since start:"; xid
python3 "$HERE/table_bench.py" report "$J" --ours-ref ours-27b --fork-ref fork-e6 > "$OUT/TABLE.md"
python3 - "$J" >> "$OUT/TABLE.md" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ref = {}
for r in rows:
    if r.get("kind") == "decode" and r.get("label") == "fork-e6" and r.get("ok"): ref.setdefault(r["prompt"], r["text"])
rs = [r for r in rows if r.get("kind") == "decode" and r.get("label") == "ours-27b" and r.get("ok")]
if ref and rs:
    ex = sum(1 for r in rs if ref.get(r["prompt"]) == r["text"])
    print(f"\n- ours-27b vs fork-e6 (different engines, greedy): {ex}/{len(rs)} identical texts")
PY
echo; cat "$OUT/TABLE.md"
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; $FAILS failed steps; log $OUT/run.log"
[ $FAILS = 0 ] && echo "RESULT: PASS (all measurements taken)" || echo "RESULT: PARTIAL ($FAILS failed steps)"
