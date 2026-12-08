#!/bin/bash
# CPU PTQ1_0 kernel for the 27B planner (thread "Build a 27B planner with 9B worker agents", user decision
# 2026-12-08). One bundled laptop run, ~30-35 min:
#   A kernel   ptq1_cpu_bench (fork AVX2 vec_dot vs multi-column kernel, 27B FFN shapes, 6 threads): identical? GMAC/s
#   B build    patched fork (cpukern/fork-ptq1-gemm.patch on prism-b12128-d7b2896), CPU-only, -march=native
#   C bench    llama-bench 27B -ngl 0 -t 6, GGML_PTQ1_GEMM=0 (fork path) vs 1 (new): pp64, pp256 (new only), tg16
#   D same     llama-server greedy 24 tokens after a ~300-token prompt, both settings: identical text?
#   E feas     run_feas.sh with the patched build, -t 4, phases "both relay" (the clean relay rerun)
# Out: experiments/planner/cpukern_runs/<time>/run.log (SUMMARY lines at the end).
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; K="$HERE/cpukern"
MODEL27=${MODEL27:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
SRC0=${SRC0:-$HOME/1060/backends/src/prism-llama.cpp}; SRC=$HOME/1060/backends/src/prism-ptq1cpu
B=$HOME/1060/backends/builds/prism-ptq1cpu; TAG=d7b28968306207fd176e7ff10796ccb6be607865
PARTS=${PARTS:-"kernel build bench same feas"}
OUT="$HERE/cpukern_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }; FAILS=0
echo "== run_cpukern.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) model $MODEL27"
[ -f "$MODEL27" ] || { echo "RESULT: FAIL (no 27B GGUF)"; exit 1; }
grep -m1 "model name" /proc/cpuinfo; free -m | sed -n 2,3p
for P in $PARTS; do case $P in
  kernel) echo; echo "===== [$(ts)] A kernel bench"
          gcc -O3 -march=native -fopenmp "$K/ptq1_cpu_bench.c" -o "$OUT/ptq1_cpu_bench" -lm && "$OUT/ptq1_cpu_bench" 6 1 4 16 64 256 || FAILS=$((FAILS + 1)) ;;
  build)  echo; echo "===== [$(ts)] B build patched fork (CPU only)"
          [ -d "$SRC0/.git" ] || { echo "no fork source at $SRC0"; FAILS=$((FAILS + 1)); continue; }
          if [ ! -d "$SRC" ]; then git -C "$SRC0" worktree add -q --detach "$SRC" $TAG || { FAILS=$((FAILS + 1)); continue; }; fi
          git -C "$SRC" checkout -q -f --detach $TAG && git -C "$SRC" clean -qfd ggml/src/ggml-cpu && git -C "$SRC" apply "$K/fork-ptq1-gemm.patch" \
            || { echo "patch failed"; FAILS=$((FAILS + 1)); continue; }
          t0=$(date +%s)
          cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DGGML_NATIVE=ON -DLLAMA_CURL=OFF \
                -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF > "$OUT/cmake.log" 2>&1 &&
          nice cmake --build "$B" -j4 --target llama-server llama-bench >> "$OUT/cmake.log" 2>&1 \
            && echo "built in $(( $(date +%s) - t0 )) s: $B/bin" || { tail -20 "$OUT/cmake.log"; FAILS=$((FAILS + 1)); } ;;
  bench)  echo; echo "===== [$(ts)] C llama-bench 27B on CPU, 6 threads"
          for v in 0 1; do
            echo "-- GGML_PTQ1_GEMM=$v"
            if [ $v = 0 ]; then PP=64; else PP=64,256; fi
            GGML_PTQ1_GEMM=$v timeout 1200 "$B/bin/llama-bench" -m "$MODEL27" -ngl 0 -t 6 -p $PP -n 16 -r 1 2>&1 | grep -E "^\|" || FAILS=$((FAILS + 1))
          done ;;
  clean)  echo; echo "===== [$(ts)] F clean warm A/B: nothing else running, 27B file read into the page cache first, 4 interleaved runs"
          pgrep -l -x 'bonsai_serve|llama-server|llama-bench|cc1|cc1plus' && echo "WARNING: other heavy processes running"
          t0=$(date +%s); cat "$MODEL27" > /dev/null; echo "warm read $(( $(date +%s) - t0 )) s"; free -m | sed -n 2,3p
          for v in 1 0 1 0; do
            m0=$(awk '/^pgmajfault/{print $2}' /proc/vmstat)
            echo "-- GGML_PTQ1_GEMM=$v"
            GGML_PTQ1_GEMM=$v timeout 900 "$B/bin/llama-bench" -m "$MODEL27" -ngl 0 -t 6 -p 128 -n 16 -ub ${UB:-64} -r 1 2>&1 | grep -E "^\| .*(pp|tg)" || FAILS=$((FAILS + 1))
            echo "   major faults during run: $(( $(awk '/^pgmajfault/{print $2}' /proc/vmstat) - m0 )); $(free -m | awk '/Mem:/{print "avail " $7 " MiB"}')"
          done ;;
  ramaudit) echo; echo "===== [$(ts)] H RAM audit: who uses memory, and the 27B with a smaller compute buffer"
          grep -E "MemTotal|MemFree|MemAvailable|^Cached|Buffers|AnonPages|Shmem:|SwapTotal|SwapFree|Mlocked" /proc/meminfo
          echo "-- top processes by RSS (MiB; names only, never command lines: they can hold tokens)"; ps -eo rss=,comm= --sort=-rss | head -15 | awk '{printf "%6d %s\n", $1/1024, $2}'
          echo "-- tmux sessions: $(tmux ls 2>/dev/null | cut -d: -f1 | tr '\n' ' ')"
          echo "-- per-token working set of the 27B (all but token_embd): ~5395 MiB"
          cat "$MODEL27" > /dev/null
          for ub in 512 64; do
            m0=$(awk '/^pgmajfault/{print $2}' /proc/vmstat)
            echo "-- GEMM=1 -ub $ub"
            GGML_PTQ1_GEMM=1 timeout 900 "$B/bin/llama-bench" -m "$MODEL27" -ngl 0 -t 6 -p 64 -n 16 -ub $ub -r 1 2>&1 | grep -E "^\| .*(pp|tg)" || FAILS=$((FAILS + 1))
            echo "   major faults: $(( $(awk '/^pgmajfault/{print $2}' /proc/vmstat) - m0 ))"
          done ;;
  ram9)   echo; echo "===== [$(ts)] G RAM used by the 9B side (serve.py --agents 4 --agent-ctx 4096), idle after load"
          M9=${MODEL9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}; BON="$HERE/../llmasm/bonsai"
          gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || { FAILS=$((FAILS + 1)); continue; }
          python3 "$BON/serve.py" --model "$M9" --profile off --agents 4 --agent-ctx 4096 --port 8095 > "$OUT/ram9.log" 2>&1 & SP=$!
          for i in $(seq 1 900); do curl -sf http://127.0.0.1:8095/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
          sleep 5; free -m | sed -n 2,3p
          for p in $(pgrep -f "serve.py --model $M9") $(pgrep -x bonsai_serve); do
            echo "   $(cat /proc/$p/comm) pid $p: $(grep -E 'VmHWM|RssAnon|RssFile|RssShmem' /proc/$p/status | tr -s ' \n' ' ')"
          done
          pkill -TERM -P $SP 2>/dev/null; kill $SP 2>/dev/null; wait $SP 2>/dev/null ;;
  same)   echo; echo "===== [$(ts)] D identical text check (llama-server, greedy, 24 tokens)"
          for v in 0 1; do
            GGML_PTQ1_GEMM=$v "$B/bin/llama-server" -m "$MODEL27" -ngl 0 -t 6 -c 2048 -np 1 --host 127.0.0.1 --port 8096 > "$OUT/same_$v.log" 2>&1 & SP=$!
            for i in $(seq 1 600); do curl -sf http://127.0.0.1:8096/health >/dev/null && break; sleep 0.5; done
            python3 - "$v" "$OUT" <<'PY'
import json, sys, time, urllib.request
v, out = sys.argv[1], sys.argv[2]
prompt = ("The following is a design note about a two-tier coding system in which a large planner model streams "
          "structured events to several small worker agents. ") * 12 + "\nSummary of the design in one sentence:"
b = {"prompt": prompt, "n_predict": 24, "temperature": 0, "cache_prompt": False}
t = time.time()
r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8096/completion", json.dumps(b).encode(),
                                     {"Content-Type": "application/json"}), timeout=1800))
tm = r.get("timings", {})
print(f"GGML_PTQ1_GEMM={v}: prompt {tm.get('prompt_n')} tok at {tm.get('prompt_per_second', 0):.2f} tok/s, "
      f"gen {tm.get('predicted_per_second', 0):.2f} tok/s, wall {time.time() - t:.0f} s; text {r['content']!r}")
open(f"{out}/same_{v}.txt", "w").write(r["content"])
PY
            kill $SP; wait $SP 2>/dev/null
          done
          cmp -s "$OUT/same_0.txt" "$OUT/same_1.txt" && echo "SAME: identical text" || { echo "SAME: TEXT DIFFERS"; FAILS=$((FAILS + 1)); } ;;
  feas)   echo; echo "===== [$(ts)] E feasibility rerun with the patched build (-t 4, both + relay)"
          FORK="$B/bin" BUILD_CPU=0 UB27=${UB:-64} T27=4 PHASES="both relay" "$HERE/run_feas.sh" > /dev/null 2>&1
          d=$(ls -td "$HERE"/feas_runs/*/ | head -1); cat "$d/SUMMARY.md"
          grep -E "^(PLAN|RELAY|LOAD|RESULT|MEMORY)" "$d/run.log" | tail -30
          grep -q "RESULT: PASS" "$d/run.log" || FAILS=$((FAILS + 1)) ;;
esac; done
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; $FAILS failed steps; log $OUT/run.log"
[ $FAILS = 0 ] && echo "RESULT: PASS" || echo "RESULT: PARTIAL ($FAILS failed steps)"
