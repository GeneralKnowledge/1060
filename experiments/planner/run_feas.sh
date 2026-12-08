#!/bin/bash
# Step 1 of the 27B-planner / 9B-workers system (thread "Build a 27B planner with 9B worker agents"):
# can Bonsai-27B PTQ1_0 run on the CPU (llama.cpp, PrismML fork) while Bonsai-9B agents run on the GPU (our engine)?
# One bundled laptop run, ~25-35 min (the CPU-only build adds ~5-10 min the first time). Phases:
#   0 info      RAM/swap/CPU flags, model sizes, how much of each GGUF is in the page cache
#   1 build     CPU-only, native (-march=native: AVX2/FMA/F16C) build of the fork's llama-server + llama-bench
#               (skip: BUILD_CPU=0; fallback: the existing CUDA build with the GPU hidden)
#   2 bench     llama-bench 27B on the CPU, threads 4 and 6: pp64, tg32
#   3 27b-alone llama-server 27B on CPU: load time (cold/warm = cached %), planner prompt streamed free and with the
#               JSON-lines event grammar (time to first event / first TASK, gaps, % lines that parse)
#   4 9b-alone  serve.py --agents 4 on the GPU (27B server still resident but idle): 4 concurrent streams for 45 s
#   5 both      27B planner stream (grammar) while 4 9B streams run: does each slow the other, does RAM hold?
#   6 relay     27B planner stream; each TASK/VERIFY line is handed to the 9B server the moment it completes:
#               how many 9B results come back before the 27B finishes (the core idea of the design)
# A monitor samples MemAvailable, swap, major faults and per-process RSS every second; if MemAvailable stays
# under GUARD_MIB (250) for 5 s it kills the 27B server (no swap thrash on the HDD).
# Out: experiments/planner/feas_runs/<time>/run.log + SUMMARY.md (both printed at the end).
# Env: MODEL27, MODEL9, MTP9 (unused), FORK (CUDA build bin), SRC (fork source), T27 (5), CTX27 (4096), GEN27 (160),
#      BUILD_CPU (1), GUARD_MIB (250), PHASES ("bench alone nine both relay").
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; BON="$HERE/../llmasm/bonsai"
MODEL27=${MODEL27:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
MODEL9=${MODEL9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin 2>/dev/null | head -1)}
SRC=${SRC:-$([ -f $HOME/1060/backends/src/prism-llama.cpp/CMakeLists.txt ] && echo $HOME/1060/backends/src/prism-llama.cpp)}
CPUB=$HOME/1060/backends/builds/prism-cpu-native
T27=${T27:-5}; UB27=${UB27:-512}; CTX27=${CTX27:-4096}; GEN27=${GEN27:-160}; GUARD_MIB=${GUARD_MIB:-250}; BUILD_CPU=${BUILD_CPU:-1}
PHASES=${PHASES:-"bench alone nine both relay"}
P27=8097; P9=8098; U27=http://127.0.0.1:$P27; U9=http://127.0.0.1:$P9
OUT="$HERE/feas_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"; J="$OUT/results.jsonl"; PH="$OUT/phase"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
phase() { echo "$1" > "$PH"; echo; echo "===== [$(ts)] phase $1"; free -m | sed -n 2,3p; }
echo "== run_feas.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
echo "27B: $MODEL27 ($(du -m "$MODEL27" 2>/dev/null | cut -f1) MiB)"; echo "9B: $MODEL9 ($(du -m "$MODEL9" 2>/dev/null | cut -f1) MiB)"
echo "fork CUDA bin: ${FORK:-NOT FOUND}; fork source: ${SRC:-NOT FOUND}"
[ -f "$MODEL27" ] || { echo "RESULT: FAIL (no 27B PTQ1_0 GGUF)"; exit 1; }
[ -f "$MODEL9" ] || { echo "RESULT: FAIL (no 9B GGUF)"; exit 1; }

cached() { python3 - "$1" <<'PY'
import ctypes, os, sys
f = sys.argv[1]; n = os.path.getsize(f); fd = os.open(f, os.O_RDONLY); pg = 4096
libc = ctypes.CDLL(None, use_errno=True); libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
a = libc.mmap(None, n, 1, 1, fd, 0)
vec = (ctypes.c_ubyte * ((n + pg - 1) // pg))()
if a in (None, ctypes.c_void_p(-1).value) or libc.mincore(ctypes.c_void_p(a), ctypes.c_size_t(n), vec): print("?%"); sys.exit()
print(f"{100.0 * sum(v & 1 for v in vec) / len(vec):.0f}%")
PY
}

phase 0-info
nproc; lscpu | grep -E "Model name|^CPU\(s\)|Thread|MHz"; echo "flags: $(grep -m1 -oE 'avx2|fma|f16c|avx512[a-z]*|avx_vnni' /proc/cpuinfo | sort -u | tr '\n' ' ')"
grep -E "MemTotal|MemAvailable|SwapTotal|SwapFree|Cached:" /proc/meminfo; swapon --show 2>/dev/null
echo "page cache: 27B $(cached "$MODEL27"), 9B $(cached "$MODEL9")"
echo "memlock limit: $(ulimit -l)"
nvidia-smi --query-gpu=name,memory.used,memory.total,temperature.gpu --format=csv,noheader
. "$BON/gpu_wait.sh"; gpu_wait

SP27=; SP9=; MONP=
stop27() { [ -n "$SP27" ] && { kill $SP27 2>/dev/null; wait $SP27 2>/dev/null; SP27=; }; pkill -x llama-server 2>/dev/null; sleep 1; }
stop9() { [ -n "$SP9" ] && { pkill -TERM -P $SP9 2>/dev/null; kill $SP9 2>/dev/null; wait $SP9 2>/dev/null; SP9=; }
          for i in $(seq 1 30); do pgrep -x bonsai_serve >/dev/null || break; sleep 1; done; }
cleanup() { stop27; stop9; [ -n "$MONP" ] && kill $MONP 2>/dev/null; }
trap cleanup EXIT
python3 "$HERE/feas_probe.py" mon --out "$J" --phase-file "$PH" --guard-mib "$GUARD_MIB" --guard-kill llama-server & MONP=$!

phase 1-build
BIN=; GPUHIDE=
if [ "$BUILD_CPU" = 1 ] && [ -n "$SRC" ]; then
  if [ -x "$CPUB/bin/llama-server" ]; then echo "CPU-only build already present: $CPUB"
  else
    t0=$(date +%s)
    cmake -S "$SRC" -B "$CPUB" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
          -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > "$OUT/cmake.log" 2>&1 &&
    nice cmake --build "$CPUB" -j4 --target llama-server llama-bench >> "$OUT/cmake.log" 2>&1 \
      && echo "CPU-only build done in $(( $(date +%s) - t0 )) s" || { echo "CPU-only build FAILED:"; tail -15 "$OUT/cmake.log"; }
  fi
  [ -x "$CPUB/bin/llama-server" ] && BIN="$CPUB/bin"
fi
if [ -z "$BIN" ]; then
  BIN="$FORK"; GPUHIDE=1; echo "using the CUDA build with the GPU hidden (CUDA_VISIBLE_DEVICES=)"
fi
[ -x "$BIN/llama-server" ] || { echo "RESULT: FAIL (no llama-server)"; exit 1; }
run27() { if [ -n "$GPUHIDE" ]; then CUDA_VISIBLE_DEVICES= "$@"; else "$@"; fi; }

FAILS=0
start27() {
  stop27; echo "[$(ts)] starting 27B llama-server on CPU, -t $T27 -c $CTX27 -ub $UB27 (27B $(cached "$MODEL27") cached)"
  local t0=$(date +%s.%N)
  run27 "$BIN/llama-server" -m "$MODEL27" -ngl 0 -t $T27 -c $CTX27 -ub $UB27 -np 1 --jinja --host 127.0.0.1 --port $P27 \
        > "$OUT/server27_$(date +%H%M%S).log" 2>&1 & SP27=$!
  for i in $(seq 1 1200); do curl -sf $U27/health >/dev/null && break; kill -0 $SP27 2>/dev/null || break; sleep 0.5; done
  if curl -sf $U27/health >/dev/null; then
    echo "[$(ts)] 27B up in $(awk "BEGIN{printf \"%.1f\", $(date +%s.%N) - $t0}") s; RSS: $(grep -E 'RssAnon|RssFile' /proc/$SP27/status | tr -s ' \n' ' ')"
    grep -m3 -E "system_info|CPU_REPACK|model size|CPU_Mapped|KV self size|llama_kv_cache" "$OUT"/server27_*.log | tail -4
    return 0
  fi
  echo "[$(ts)] FAIL 27B did not start:"; tail -12 "$(ls -t "$OUT"/server27_*.log | head -1)"; SP27=; FAILS=$((FAILS + 1)); return 1
}
start9() {
  stop9; echo "[$(ts)] starting 9B serve.py --agents 4 --agent-ctx 4096 on the GPU (9B $(cached "$MODEL9") cached)"
  local t0=$(date +%s.%N)
  python3 "$BON/serve.py" --model "$MODEL9" --profile off --agents 4 --agent-ctx 4096 --port $P9 > "$OUT/server9.log" 2>&1 & SP9=$!
  for i in $(seq 1 1200); do curl -sf $U9/health >/dev/null && break; kill -0 $SP9 2>/dev/null || break; sleep 0.5; done
  if curl -sf $U9/health >/dev/null; then echo "[$(ts)] 9B up in $(awk "BEGIN{printf \"%.1f\", $(date +%s.%N) - $t0}") s"; return 0; fi
  echo "[$(ts)] FAIL 9B did not start:"; tail -12 "$OUT/server9.log"; SP9=; FAILS=$((FAILS + 1)); return 1
}
gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || { echo "RESULT: FAIL (bonsai_serve build)"; exit 1; }

for P in $PHASES; do case $P in
  bench) phase 2-bench
         timeout 900 env $([ -n "$GPUHIDE" ] && echo CUDA_VISIBLE_DEVICES=) "$BIN/llama-bench" -m "$MODEL27" -ngl 0 -t 4,6 -p 64 -n 32 -r 1 2>&1 \
           | grep -vE "^(load_backend|ggml_cuda)" | tail -12 || FAILS=$((FAILS + 1)) ;;
  alone) phase 3-27b-alone
         start27 || continue
         python3 "$HERE/feas_probe.py" plan --url $U27 --out "$J" --label 27b-alone-free --gen $GEN27 || FAILS=$((FAILS + 1))
         python3 "$HERE/feas_probe.py" plan --url $U27 --out "$J" --label 27b-alone-grammar --gen $GEN27 --grammar || FAILS=$((FAILS + 1)) ;;
  nine)  phase 4-9b-alone
         [ -z "$SP27" ] && start27
         start9 || continue
         echo "27B page cache after the 9B load: $(cached "$MODEL27")"
         python3 "$HERE/feas_probe.py" load --url $U9 --out "$J" --label 9b-alone-27b-idle --conc 4 --seconds 45 || FAILS=$((FAILS + 1)) ;;
  both)  phase 5-both
         { [ -n "$SP9" ] || start9; } && { [ -n "$SP27" ] || start27; } || continue   # 9B first: its file read evicts the 27B pages
         python3 "$HERE/feas_probe.py" load --url $U9 --out "$J" --label 9b-while-27b-decodes --conc 4 --seconds 110 &
         LP=$!; sleep 2
         python3 "$HERE/feas_probe.py" plan --url $U27 --out "$J" --label 27b-while-9b-x4 --gen 128 --grammar || FAILS=$((FAILS + 1))
         wait $LP || FAILS=$((FAILS + 1)) ;;
  relay) phase 6-relay
         { [ -n "$SP9" ] || start9; } && { [ -n "$SP27" ] || start27; } || continue   # 9B first: its file read evicts the 27B pages
         python3 "$HERE/feas_probe.py" plan --url $U27 --out "$J" --label 27b-relay-to-9b --gen $GEN27 --grammar --relay-url $U9 || FAILS=$((FAILS + 1)) ;;
esac; done
phase 7-end
cleanup; MONP=
grep -h -i "xid" <(journalctl -k --since "@$START" --no-pager 2>/dev/null) | head -5
python3 "$HERE/feas_probe.py" summary --out "$J" > "$OUT/SUMMARY.md"
echo; cat "$OUT/SUMMARY.md"
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; $FAILS failed steps; log $OUT/run.log"
[ $FAILS = 0 ] && echo "RESULT: PASS (all measurements taken)" || echo "RESULT: PARTIAL ($FAILS failed steps)"
