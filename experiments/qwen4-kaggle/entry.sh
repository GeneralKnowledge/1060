#!/bin/bash
# Kaggle-side entry (packed by run_kaggle.sh): Qwen4-35B-A3B on stock llama.cpp CUDA, 2x T4.
#   A  UD-IQ2_XXS (~2-bit experts, 11.9 GB) on ONE T4        plain, then MTP drafting (2 drafts)
#   B  UD-Q4_K_XL (~4-bit, 24.7 GB) split over BOTH T4s      plain, then MTP drafting
# The engram / n-gram table (second shard, 11.5 GB, identical file in every quant) stays on the CPU
# (-ot per_layer_token_embd=CPU), as Unsloth's guide runs it. Results: /kaggle/working/qwen4/REPORT.md
set -uo pipefail
cd "$(dirname "$0")"
SRC=$PWD
W=/kaggle/working/qwen4; [ -d /kaggle/working ] || W=$PWD/out
mkdir -p "$W"
exec > >(tee -a "$W/run.log") 2>&1
T0=$(date +%s)
el() { echo "[$(( ($(date +%s) - T0) / 60 )) min] $*"; }
HF=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
API="https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main?recursive=1"
ENGRAM=UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf   # same bytes (LFS oid 419b9385...) in every UD quant
Q2=UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
Q4S=(UD-Q4_K_XL UD-IQ4_XS UD-Q3_K_XL)   # 4-bit first; smaller fallbacks only if the bigger one cannot load

{ echo "== $(date -u +%FT%TZ)"; nvidia-smi; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
  free -g; nproc; df -h / /tmp /kaggle/working /kaggle/tmp 2>/dev/null; cat "$SRC/GIT_INFO" 2>/dev/null; } > "$W/env.txt" 2>&1
cat "$W/env.txt"

# ---- model dir: the mount with the most free space (never /kaggle/working: 20 GB, and it is returned as output)
best=0; MD=""
for d in /kaggle/tmp /tmp /root /; do
  [ -d "$d" ] && [ -w "$d" ] || continue
  a=$(df -B1G --output=avail "$d" | tail -1 | tr -d ' ')
  [ "$a" -gt "$best" ] && { best=$a; MD=$d/qwen4-models; }
done
mkdir -p "$MD"; el "models in $MD ($best GB free)"
free_gb() { df -B1G --output=avail "$MD" | tail -1 | tr -d ' '; }

curl -sf "$API" -o "$W/hf_tree.json" || el "WARN: HF tree API failed (sizes unchecked)"
size_of() { python3 -c 'import json,sys
try:
  print(next(f["size"] for f in json.load(open(sys.argv[1])) if f["path"]==sys.argv[2]))
except Exception: print(0)' "$W/hf_tree.json" "$1"; }
dl() {   # dl REPO_PATH -> $MD/<basename>; resumable; checks the size against the HF API; touches .done
  local p=$1 f=$MD/$(basename "$1") want; want=$(size_of "$p")
  [ -f "$f.done" ] && return 0
  local t=$(date +%s)
  for try in 1 2 3 4 5; do
    curl -L -f -sS --retry 5 --retry-delay 5 -C - -o "$f" "$HF/$p" && break
    sleep 10
  done
  local got; got=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "$want" != 0 ] && [ "$got" != "$want" ]; then el "DOWNLOAD FAILED $p ($got of $want bytes)"; return 1; fi
  el "downloaded $(basename "$p") $((got / 1000000)) MB in $(( $(date +%s) - t )) s"; touch "$f.done"
}
wait_done() { while [ ! -f "$MD/$(basename "$1").done" ] && [ ! -f "$MD/$(basename "$1").fail" ]; do sleep 10; done; [ -f "$MD/$(basename "$1").done" ]; }
dl_bg() { ( dl "$1" || touch "$MD/$(basename "$1").fail" ) & }

# ---- downloads start now and run while llama.cpp builds
( dl "$ENGRAM" || touch "$MD/$(basename "$ENGRAM").fail"; dl "$Q2" || touch "$MD/$(basename "$Q2").fail" ) &

# ---- llama.cpp: newest release tag if it is after Qwen4 support landed (PR 33626, 2026-12-03), else master
LC=/tmp/llama.cpp
REL=$(curl -sf https://api.github.com/repos/ggml-org/llama.cpp/releases/latest | python3 -c 'import json,sys
d=json.load(sys.stdin); print(d["tag_name"] if d.get("published_at","")>="2026-12-04" else "")' 2>/dev/null)
# Kaggle's CUDA 13 toolkit has no libcuda link stub where CMake looks ("Target ggml-cuda links to
# CUDA::cuda_driver but the target was not found", run 1 here and the llm.asm qwen3 run): give CMake a
# directory with a libcuda.so, the toolkit stub if there is one, else the driver's (same fix as kaggle/qwen3_entry.sh).
CUDALIB=/tmp/cudalib; mkdir -p $CUDALIB
for f in /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so \
         $(ldconfig -p | awk '/libcuda\.so(\.1)? /{print $NF}') /usr/local/nvidia/lib64/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1; do
  [ -e "$f" ] && { ln -sf "$f" $CUDALIB/libcuda.so; echo "libcuda for linking: $f"; break; }
done
[ -e $CUDALIB/libcuda.so ] || { echo "no libcuda found; candidates:"; find / -name 'libcuda.so*' -not -path '/proc/*' 2>/dev/null | head; }
build() {   # build REF; logs go to cmake_<ref>.log / build_<ref>.log
  local tag=${1:-master}
  rm -rf "$LC"
  for t in 1 2 3; do git -c advice.detachedHead=false clone -q --depth 1 ${1:+--branch "$1"} https://github.com/ggml-org/llama.cpp "$LC" && break; sleep $((t * 15)); done
  [ -d "$LC/.git" ] || { el "clone of $tag failed"; return 1; }
  grep -rqil qwen4 "$LC/src" || { el "$tag has no Qwen4 code in src/"; return 1; }
  cmake -S "$LC" -B "$LC/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
        -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_LIBRARY_PATH=$CUDALIB > "$W/cmake_$tag.log" 2>&1 \
    || { el "cmake for $tag failed"; tail -25 "$W/cmake_$tag.log"; return 1; }
  LIBRARY_PATH=$CUDALIB${LIBRARY_PATH:+:$LIBRARY_PATH} cmake --build "$LC/build" -j"$(nproc)" --target llama-server llama-bench > "$W/build_$tag.log" 2>&1 \
    || { el "build of $tag failed"; grep -E -m 20 'error' "$W/build_$tag.log"; tail -15 "$W/build_$tag.log"; return 1; }
}
el "building llama.cpp ${REL:-master}"
if ! build "$REL"; then
  if [ -n "$REL" ]; then el "trying master"; build "" || { el "FATAL: llama.cpp build failed"; exit 1; }
  else el "FATAL: llama.cpp build failed"; exit 1; fi
fi
BIN=$LC/build/bin
echo "llama.cpp $(git -C "$LC" describe --tags --always) $(git -C "$LC" log -1 --format='%h %cI')" | tee "$W/llama_version.txt"
"$BIN/llama-server" --version >> "$W/llama_version.txt" 2>&1
el "build done"

# ---- flags this build knows (the Unsloth guide's flags, only where present)
HELP=$("$BIN/llama-server" --help 2>&1)
has() { grep -q -- "$1" <<< "$HELP"; }
BASE=(-ngl 99 -c 32768 --jinja -np 1 -ot per_layer_token_embd=CPU)
has --load-mode && BASE+=(--load-mode mmap)
has --lazy-mode && BASE+=(--lazy-mode on)
has --no-webui && BASE+=(--no-webui)
MTP=()
if has --spec-type; then MTP=(--spec-type draft-mtp); has --spec-draft-n-max && MTP+=(--spec-draft-n-max 2); fi
echo "base flags: ${BASE[*]}"; echo "mtp flags: ${MTP[*]:-(none: this build has no --spec-type)}"
grep -E -- '--(load-mode|lazy-mode|spec-type|spec-draft|ple|moe-cache|override-tensor|split-mode)' <<< "$HELP" > "$W/server_flags.txt"

bench() {   # bench TAG GPUS PARTS [extra bench args] -- server args
  local tag=$1 gpus=$2 parts=$3; shift 3
  el "== $tag on GPU $gpus ($parts)"
  CUDA_VISIBLE_DEVICES=$gpus timeout 7200 python3 -I "$SRC/bench.py" --bin "$BIN" --tag "$tag" --out "$W" --parts "$parts" "$@"
}
lbench() {   # llama-bench pp512 / tg128, engram on CPU (side check; HTTP-free numbers)
  CUDA_VISIBLE_DEVICES=$2 timeout 900 "$BIN/llama-bench" -m "$1" -ngl 99 -ot per_layer_token_embd=CPU -p 512 -n 128 -r 3 -o md \
    > "$W/llama_bench_$3.md" 2> "$W/llama_bench_$3.err" || el "llama-bench $3 failed (see llama_bench_$3.err)"
  tail -c 3000 "$W/llama_bench_$3.err" > "$W/llama_bench_$3.err.tail"; rm -f "$W/llama_bench_$3.err"
  cat "$W/llama_bench_$3.md"
}

# ---- A: 2-bit on one T4
if wait_done "$ENGRAM" && wait_done "$Q2"; then
  M2=$MD/$(basename "$Q2")
  bench iq2 0 load,sanity,prompt,decode,easy,hard -- -m "$M2" "${BASE[@]}"
  [ ${#MTP[@]} -gt 0 ] && bench iq2_mtp 0 load,decode,easy --mtp -- -m "$M2" "${BASE[@]}" "${MTP[@]}"
  lbench "$M2" 0 iq2
else el "SKIP A: 2-bit download failed"; fi
el "free disk $(free_gb) GB"; rm -f "$MD/$(basename "$Q2")"*

# ---- B: 4-bit split over both T4s (falls back to a smaller quant only if it cannot load)
for Q in "${Q4S[@]}"; do
  P=$Q/Qwen4-35B-A3B-$Q-00001-of-00002.gguf
  dl "$P" || { rm -f "$MD/$(basename "$P")"; continue; }
  M4=$MD/$(basename "$P")
  ln -sf "$MD/$(basename "$ENGRAM")" "$MD/Qwen4-35B-A3B-$Q-00002-of-00002.gguf"   # same engram shard bytes
  tag=$(echo "${Q#UD-}" | tr 'A-Z' 'a-z')
  bench "$tag" 0,1 load,sanity,prompt,decode,easy,hard -- -m "$M4" "${BASE[@]}" -sm layer
  if python3 -c 'import json,sys; sys.exit(0 if "load_s" in json.load(open(sys.argv[1])) else 1)' "$W/$tag.json"; then
    [ ${#MTP[@]} -gt 0 ] && bench "${tag}_mtp" 0,1 load,decode,easy --mtp -- -m "$M4" "${BASE[@]}" -sm layer "${MTP[@]}"
    lbench "$M4" 0,1 "$tag"
    break
  fi
  el "$Q did not load; trying the next smaller quant"; rm -f "$M4"*
done

python3 -I "$SRC/report.py" "$W" > "$W/REPORT.md"; cat "$W/REPORT.md"
el "all done"
