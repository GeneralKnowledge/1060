#!/usr/bin/env bash
# K1 step 2: build the PrismML fork (d7b2896) with the Pascal PTQ1_0 mat-vec, check it, and A/B the 27B.
# Run on the laptop from anywhere:  bash run_k1_fork.sh [build|test|bench|all]   (default all)
# Touches only: ~/1060/backends/src/prism-k1 (git worktree), ~/1060/backends/builds/prism-d7b289683-k1, ~/k1/fork-out.
# The stock build ~/1060/backends/builds/prism-d7b289683 is not modified.
set -uo pipefail
STEP=${1:-all}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC0=~/1060/backends/src/prism-llama.cpp
SRC=~/1060/backends/src/prism-k1
BLD=~/1060/backends/builds/prism-d7b289683-k1
STOCK=~/1060/backends/builds/prism-d7b289683/bin
M=~/1060/models/Ternary-Bonsai-2-27B-PTQ1_0.gguf
OUT=~/k1/fork-out; mkdir -p "$OUT"
export GGML_NO_BACKTRACE=1
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
gpu_free() {  # wait (max 10 min) until no compute process holds the GPU
  for i in $(seq 1 20); do
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
    [ "$n" = 0 ] && return 0
    log "GPU busy ($n process(es)), waiting 30 s"; sleep 30
  done
  log "GPU still busy after 10 min, giving up"; exit 3
}

if [ "$STEP" = build ] || [ "$STEP" = all ]; then
  if [ ! -d "$SRC" ]; then git -C "$SRC0" worktree add --detach "$SRC" d7b28968306207fd176e7ff10796ccb6be607865 || exit 1; fi
  python3 "$HERE/apply_patch.py" "$SRC" || grep -q mmvq-ptq1-pascal "$SRC/ggml/src/ggml-cuda/mmvq.cu" || exit 1
  log "configure + build (about 18 min at -j3)"
  CUDACXX=/usr/lib/nvidia-cuda-toolkit/bin/nvcc CUDAHOSTCXX=g++-12 cmake -S "$SRC" -B "$BLD" -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF > "$OUT/cmake.log" 2>&1 || { log "cmake failed"; tail -20 "$OUT/cmake.log"; exit 1; }
  /usr/bin/time -v cmake --build "$BLD" -j3 --target llama-bench llama-completion test-backend-ops > "$OUT/build.log" 2>&1 \
    || { log "build failed"; grep -E "error" "$OUT/build.log" | head -20; exit 1; }
  grep -E "Elapsed|Maximum resident" "$OUT/build.log" | tee -a "$OUT/run.log"
  log "build ok"
fi
B=$BLD/bin

if [ "$STEP" = test ] || [ "$STEP" = all ]; then
  gpu_free
  log "correctness: test-backend-ops MUL_MAT ptq1_0 (new path on, then off)"
  GGML_CUDA_PTQ1_PASCAL=1 "$B/test-backend-ops" -b CUDA0 -o MUL_MAT -p 'type_a=ptq1_0' > "$OUT/tbo_on.txt" 2>&1
  GGML_CUDA_PTQ1_PASCAL=0 "$B/test-backend-ops" -b CUDA0 -o MUL_MAT -p 'type_a=ptq1_0' > "$OUT/tbo_off.txt" 2>&1
  for f in on off; do echo "$f: $(grep -c ' OK' "$OUT/tbo_$f.txt") OK, $(grep -c 'FAIL' "$OUT/tbo_$f.txt") FAIL, $(grep -E 'tests passed' "$OUT/tbo_$f.txt")" | tee -a "$OUT/run.log"; done
  log "mat-vec speed at 27B shapes, new path on vs off"
  for f in 1 0; do
    GGML_CUDA_PTQ1_PASCAL=$f "$B/test-backend-ops" perf -b CUDA0 -o MUL_MAT -p 'type_a=ptq1_0.*n=1,' 2>&1 | grep 'n=1,' \
      | sed -E 's/.*m=([0-9]+),n=1,k=([0-9]+).* ([0-9.]+) us\/run.*/\1 x \2: \3 us/' | sort -u > "$OUT/perf_$f.txt"
  done
  paste "$OUT/perf_0.txt" "$OUT/perf_1.txt" | sed 's/^/off | on: /' | tee -a "$OUT/run.log"
fi

if [ "$STEP" = bench ] || [ "$STEP" = all ]; then
  gpu_free
  free -m | tee -a "$OUT/run.log"
  log "27B greedy text, new path off vs on (ngl 58, 48 tokens)"
  P="The three most important ideas in computer science are"
  for f in 0 1; do
    GGML_CUDA_PTQ1_PASCAL=$f "$B/llama-completion" -m "$M" -ngl 58 -fa 1 -ctk q8_0 -ctv q8_0 -c 1024 -np 1 \
      -p "$P" -n 48 --temp 0 --seed 1 -no-cnv > "$OUT/text_$f.txt" 2> "$OUT/text_$f.log"
    grep -E "eval time" "$OUT/text_$f.log" | grep -v prompt | sed "s/^/path=$f /" | tee -a "$OUT/run.log"
  done
  if cmp -s "$OUT/text_0.txt" "$OUT/text_1.txt"; then log "greedy text IDENTICAL"; else log "greedy text DIFFERS:"; diff "$OUT/text_0.txt" "$OUT/text_1.txt" | tee -a "$OUT/run.log"; fi
  log "27B llama-bench tg64 at the E6 setting (ngl 62), interleaved off/on/off/on"
  for f in 0 1 0 1; do
    GGML_CUDA_PTQ1_PASCAL=$f "$B/llama-bench" -m "$M" -ngl 62 -fa 1 -ctk q8_0 -ctv q8_0 -b 2048 -ub 128 -p 0 -n 64 -r 2 -o md 2>/dev/null \
      | grep -E "tg64" | sed "s/^/path=$f /" | tee -a "$OUT/run.log"
  done
fi
log "done; results in $OUT/run.log"
