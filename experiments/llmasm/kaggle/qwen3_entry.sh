#!/bin/bash
# K3 on Kaggle (internet on): Qwen3-0.6B Q8_0 greedy decode on the T4 through raw RM ioctls
# (nvt.h + the 1060's qwen3_pascal.c, unchanged apart from the header), against llama.cpp CUDA
# on the same GPU and GGUF. Order: our engine's unit tests, our engine, llama.cpp (llama-bench and
# llama-server with the same prompt ids), then correctness: our greedy ids vs llama.cpp's
# (compare_ids.py, near-tie aware) and a teacher-forced check against the fp32 NumPy reference.
LOG=/kaggle/working/qwen3.log; [ -d /kaggle/working ] || LOG=qwen3.log
exec > >(tee "$LOG") 2>&1
W=/tmp/k3; mkdir -p $W
MODEL=$W/Qwen3-0.6B-Q8_0.gguf
NGEN=${NGEN:-128}; RUNS=${RUNS:-3}
LLAMA_TAG=${LLAMA_TAG:-b12021}
nvidia-smi --query-gpu=index,name,driver_version,clocks.max.sm,clocks.max.mem,power.limit --format=csv,noheader
echo "== download model"
t=$(date +%s); curl -sL --fail -o $MODEL https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf || { echo "download failed (is internet on for this notebook?)"; exit 1; }
ls -la $MODEL; echo "took $(( $(date +%s) - t )) s"
echo "== build llama.cpp $LLAMA_TAG for sm_75 in the background"
# Kaggle's CUDA 13 toolkit has no libcuda link stub where CMake looks, so CUDA::cuda_driver was not
# found (run 1). Give CMake a directory with a libcuda.so: the toolkit stub if there is one, else the driver's.
CUDALIB=$W/cudalib; mkdir -p $CUDALIB
for f in /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so \
         $(ldconfig -p | awk '/libcuda\.so(\.1)? /{print $NF}') /usr/local/nvidia/lib64/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1; do
  [ -e "$f" ] && { ln -sf "$f" $CUDALIB/libcuda.so; echo "libcuda for linking: $f"; break; }
done
[ -e $CUDALIB/libcuda.so ] || { echo "no libcuda found; candidates:"; find / -name 'libcuda.so*' -not -path '/proc/*' 2>/dev/null | head; }
# Pinned tag only, with retries: the old fallback to master pulled in a web-UI asset step that fails
# to build here (bundle run 2026-12-06), which cost the whole llama.cpp comparison.
( cd $W && for t in 1 2 3 4; do rm -rf llama.cpp; git -c advice.detachedHead=false clone -q --depth 1 --branch $LLAMA_TAG https://github.com/ggml-org/llama.cpp && break; echo "clone of $LLAMA_TAG failed (try $t)"; sleep $((t * 15)); done \
  && cd llama.cpp && git log -1 --format='llama.cpp %h %cd' \
  && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_LIBRARY_PATH=$CUDALIB >/dev/null \
  && cmake --build build -j"$(nproc)" --target llama-bench llama-tokenize llama-simple llama-server >/dev/null && echo LLAMA_BUILD_OK ) > $W/llama_build.log 2>&1 &
BUILD_PID=$!
echo "== build our engine"
sed 's/#include "nvp.h"/#include "nvt.h"/' qwen3_pascal.c > qwen3_turing.c
gcc -O2 -Wall -Wno-unused-function -o qwen3_turing qwen3_turing.c -lm || exit 1
cp qwen3_kernels_sm75.cubin qwen3_kernels.cubin; cp test_kernels_sm75.cubin test_kernels.cubin
echo "== our engine: unit tests (quant kernels under QMD variants, ids/warp probes)"
FAIL=0
set -o pipefail
QWEN3_UNIT=1 timeout 120 ./qwen3_turing $MODEL qwen3_kernels.cubin 1 | grep -vE '^\[qwen3\] [0-9]+ layers' || { echo "unit tests: engine exited non-zero"; FAIL=1; }
echo "== waiting for the llama.cpp build"
wait $BUILD_PID; tail -3 $W/llama_build.log
BIN=$W/llama.cpp/build/bin
PROMPT="Once upon a time, in a small village by the sea,"
TOKS=""
[ -x $BIN/llama-tokenize ] && TOKS=$($BIN/llama-tokenize -m $MODEL -p "$PROMPT" --ids 2>/dev/null | tail -1 | tr -d '[] ')
if [ -z "$TOKS" ]; then PROMPT="Hello, world!"; TOKS="9707,11,1879,0"; echo "(no llama-tokenize: using the known ids of \"$PROMPT\")"; fi
echo "prompt: $PROMPT"; echo "prompt tokens: $TOKS"
echo "== our engine: $RUNS run(s), $NGEN tokens"
OURS=()
for i in $(seq 1 $RUNS); do
  timeout 300 ./qwen3_turing $MODEL qwen3_kernels.cubin "$TOKS" $NGEN 1024 > run$i.log 2>&1; r=$?; echo "exit $r"; [ $r -eq 0 ] || FAIL=1
  grep -E 'staging|uploaded|pushbuffer|prompt|decode|FAIL|nvt' run$i.log
  v=$(sed -n 's/.*decode [0-9]* tokens:.*(\([0-9.]*\) tok\/s.*/\1/p' run$i.log); [ -n "$v" ] && [ $i -gt 1 ] && OURS+=("$v")
done
IDS=$(grep generated: run1.log | sed 's/.*generated: //')
for i in $(seq 2 $RUNS); do [ "$(grep generated: run$i.log | sed 's/.*generated: //')" = "$IDS" ] || { echo "run $i produced different tokens from run 1"; FAIL=1; }; done
[ $(echo "$IDS" | tr ',' '\n' | grep -c .) -eq $NGEN ] || { echo "run 1 did not produce $NGEN tokens"; FAIL=1; }
echo "== our text"
GGUF_PY=$W/llama.cpp/gguf-py python3 detok.py $MODEL "$IDS" 2>&1 | head -c 700; echo
LLAMA=()
if [ -x $BIN/llama-bench ] && [ -x $BIN/llama-server ]; then
  echo "== llama-bench tg$NGEN, CUDA, all layers on GPU"
  $BIN/llama-bench -m $MODEL -ngl 99 -p 0 -n $NGEN -r 3 2>/dev/null | grep -E 'model|tg|---'
  $BIN/llama-bench -m $MODEL -ngl 99 -p 0 -n $NGEN -r 3 -fa 1 2>/dev/null | grep -E 'tg'
  echo "== llama-server, same prompt ids, greedy, $NGEN tokens (warm-up + 3)"
  $BIN/llama-server -m $MODEL -ngl 99 -np 1 -c 1024 --port 8099 --host 127.0.0.1 > $W/server.log 2>&1 & SPID=$!
  for i in $(seq 1 240); do curl -sf http://127.0.0.1:8099/health >/dev/null && break; sleep 0.5; done
  for k in 0 1 2 3; do
    curl -sf http://127.0.0.1:8099/completion -H 'Content-Type: application/json' \
      -d "{\"prompt\": [$TOKS], \"n_predict\": $NGEN, \"temperature\": 0, \"top_k\": 1, \"cache_prompt\": false, \"n_probs\": 2, \"ignore_eos\": true}" > $W/llama.json \
      || { echo "llama request $k failed"; tail -5 $W/server.log; FAIL=1; continue; }
    V=$(python3 -c 'import json,sys; t=json.load(open(sys.argv[1]))["timings"]; print("%.2f %d" % (t["predicted_per_second"], t["predicted_n"]))' $W/llama.json) || { FAIL=1; continue; }
    echo "llama run $k: ${V#* } tokens, ${V%% *} tok/s$([ $k = 0 ] && echo ' (warm-up)')"
    [ "${V#* }" = "$NGEN" ] || { echo "llama generated ${V#* } tokens, expected $NGEN"; FAIL=1; }
    [ $k != 0 ] && LLAMA+=("${V%% *}")
  done
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
  echo "== our engine again (after llama.cpp)"
  timeout 300 ./qwen3_turing $MODEL qwen3_kernels.cubin "$TOKS" $NGEN 1024 > run_after.log 2>&1 || FAIL=1
  grep -E 'decode|FAIL' run_after.log
  v=$(sed -n 's/.*decode [0-9]* tokens:.*(\([0-9.]*\) tok\/s.*/\1/p' run_after.log); [ -n "$v" ] && OURS+=("$v")
  python3 - "${OURS[*]}" "${LLAMA[*]}" <<'PY' || FAIL=1
import statistics, sys
o = [float(x) for x in sys.argv[1].split()]; l = [float(x) for x in sys.argv[2].split()]
s = lambda v: f"median {statistics.median(v):.1f}, min {min(v):.1f}, max {max(v):.1f} (n={len(v)})" if v else "no data"
print("== summary, steady-state decode tok/s (cold first run and llama warm-up excluded)")
print("no-CUDA engine :", s(o)); print("llama.cpp CUDA :", s(l))
if o and l: print(f"speed-up (medians): {statistics.median(o) / statistics.median(l):.2f}x")
sys.exit(0 if o and l else 1)
PY
  echo "== greedy ids vs llama.cpp (near-tie aware)"
  python3 compare_ids.py "$IDS" $W/llama.json || FAIL=1
  echo "== llama.cpp greedy text"
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["content"][:700])' $W/llama.json
else
  echo "llama.cpp build failed:"; tail -30 $W/llama_build.log; FAIL=1
fi
if [ -n "$SKIP_REF" ]; then echo "== fp32 teacher-forced check skipped (SKIP_REF; passed on the T4 2026-12-06: 26/29, 3 near-ties)"; else
echo "== teacher-forced check vs the fp32 NumPy reference, ${REF_N:=16} positions"
REFLOG=$W/ref_free.log
timeout 900 python3 ref_generate.py $MODEL "$TOKS" $REF_N "$IDS" > $REFLOG 2>&1; tail -2 $REFLOG
RIDS=$(grep 'reference ids:' $REFLOG | sed 's/reference ids: //')
if [ -n "$RIDS" ]; then
  SEQ="$TOKS,$RIDS"
  FORCED_OURS=$(timeout 120 ./qwen3_turing $MODEL qwen3_kernels.cubin "$SEQ" 1 1024 | grep 'argmax per position' | sed 's/.*position: //')
  timeout 900 python3 ref_generate.py --forced $MODEL "$SEQ" "$FORCED_OURS" 2>&1 | tail -1 | tee $W/forced.txt
  # pass if every disagreement with fp32 is a near-tie
  python3 -c 'import re,sys; m=re.search(r"(\d+) differ, (\d+) of them near-ties", open(sys.argv[1]).read()); sys.exit(0 if m and m.group(1)==m.group(2) else 1)' $W/forced.txt \
    || { echo "teacher-forced check: a non-near-tie disagreement with fp32"; FAIL=1; }
else
  echo "fp32 reference did not finish"; FAIL=1
fi
fi
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
[ $FAIL -eq 0 ] && echo "K3 OK" || echo "K3: at least one step failed (see above)"
exit $FAIL
