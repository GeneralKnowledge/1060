#!/bin/bash
# G0 of the Qwen4 -> Bonsai distillation track (experiments/distil-q4/PLAN.md): is Qwen4 enough better than our
# Bonsai students to be worth distilling, and is its cheap 2-bit quant a faithful teacher?  Kaggle side, 2x T4.
#
#   capability benchmark v1, core tier (1,030 items, frozen; code from GeneralKnowledge/1060 @ CAP_SHA), greedy,
#   served by llama-server with 4 slots:
#     GPU 0  T-iq2      Qwen4-35B-A3B UD-IQ2_XXS, stock llama.cpp   thinking off, then fidelity dump (48 dev prompts)
#            T-iq2-dev  same model on DEV items (maths/code/STEM/knowledge) -> llama-imatrix per task group ->
#                       expert routing statistics (direct-conversion study C2 groundwork; dev only, never eval)
#            C1-noPLE   same model with the 20.5B n-gram table zeroed (= PLE removed exactly), core, thinking off
#            T-iq2-think on gsm8k/math500/mbppplus core (time allowing)
#     GPU 1  C2-G192 / C2-CM128 / C2-CM96  Qwen4 IQ2 with routed experts pruned to 192 (general) / 128 and 96
#                       (maths+code keep lists), core, thinking off (direct-compression track, DIRECT.md 2c)
#     GPU 1  K4         Ternary-Bonsai-2-4B Q2_0, PrismML fork      thinking off, then K4-think on the same subset
#            K9         Ternary-Bonsai-2-9B Q2_0, PrismML fork      thinking off
#            F4         Qwen3.5-4B Q8_0, stock llama.cpp            thinking off (the student's FP starting point)
#     both   T-q4       Qwen4 UD-Q4_K_XL split over both T4s       thinking off + fidelity score (teacher-forced)
#   Results: /kaggle/working/g0/REPORT.md (+ SUMMARY.md tables, summary.json, fidelity.json, per-arm logs).
#   Replies (benchmark texts) stay in the private Kaggle output under private/, never in the repo.
# Every arm resumes from its own gen_<arm>.jsonl, so a rerun with RESUME_DIR=<old output>/g0 skips finished requests.
set -uo pipefail
cd "$(dirname "$0")"
SRC=$PWD
W=${W:-/kaggle/working/g0}; [ -d /kaggle/working ] || W=${W:-$PWD/out}
mkdir -p "$W"; exec > >(tee -a "$W/run.log") 2>&1
T0=$(date +%s); el() { echo "[$(( ($(date +%s) - T0) / 60 )) min] $*"; }
BUDGET_MIN=${BUDGET_MIN:-660}   # Kaggle stops a session at 12 h; optional parts start only while this much is left
left() { echo $(( BUDGET_MIN - ($(date +%s) - T0) / 60 )); }
CAP_SHA=58f510ac8541da351008c02e755662e10e93ee5a      # capability benchmark v1 (PR 47, branch ivacpq)
FORK_SHA=cefef7c9d1415814ef2d00ca721ee1b8a6984d55     # PrismML-Eng/llama.cpp, same pin as Kaggle bundle v8
U=https://huggingface.co
Q4H=$U/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
ENGRAM=UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf   # identical bytes in every UD quant
Q2=UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf
Q4=UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
B4=$U/prism-ml/Ternary-Bonsai-2-4B-gguf/resolve/main/Ternary-Bonsai-2-4B-Q2_0.gguf
B9=$U/prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/main/Ternary-Bonsai-2-9B-Q2_0.gguf
F4=$U/unsloth/Qwen3.5-4B-GGUF/resolve/main/Qwen3.5-4B-Q8_0.gguf
NP=4; CTX=32768        # 4 slots x 8K (thinking arms: prompt + 4x the task's max_tokens)
THINK_TASKS=gsm8k,math500,mbppplus
DRY=${DRY:-}            # DRY=1: no GPU, no downloads, no builds (checks the script's plumbing with fake servers)

{ echo "== $(date -u +%FT%TZ)"; nvidia-smi 2>&1 | head -20; free -g; nproc; df -h / /tmp /kaggle/working 2>/dev/null
  cat "$SRC/GIT_INFO" 2>/dev/null; } > "$W/env.txt"; cat "$W/env.txt"

# ---- model dir: the mount with the most free space (never /kaggle/working: 20 GB, returned as output)
best=0; MD=""
for d in /kaggle/tmp /tmp /root; do
  [ -d "$d" ] && [ -w "$d" ] || continue
  a=$(df -B1G --output=avail "$d" | tail -1 | tr -d ' '); [ "$a" -gt "$best" ] && { best=$a; MD=$d/g0-models; }
done
mkdir -p "$MD"; el "models in $MD ($best GB free)"
dl() {   # dl URL -> $MD/<basename>, resumable, size checked against the HF API; .done / .fail markers
  local url=$1 f=$MD/$(basename "$1")
  [ -f "$f.done" ] && return 0
  [ -n "$DRY" ] && { echo dry > "$f"; touch "$f.done"; return 0; }
  local repo path want
  repo=$(echo "$url" | sed -E 's#https://huggingface.co/([^/]+/[^/]+)/resolve/main/.*#\1#')
  path=${url#*/resolve/main/}
  want=$(curl -sf "$U/api/models/$repo/tree/main/$(dirname "$path")" | python3 -c 'import json,sys
p=sys.argv[1]
print(next((f.get("size",0) for f in json.load(sys.stdin) if f["path"]==p),0))' "$path" 2>/dev/null || echo 0)
  local t=$(date +%s)
  for try in 1 2 3 4 5; do curl -L -f -sS --retry 5 --retry-delay 5 -C - -o "$f" "$url" && break; sleep 10; done
  local got; got=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "${want:-0}" != 0 ] && [ "$got" != "$want" ]; then el "DOWNLOAD FAILED $(basename "$f") ($got of $want)"; touch "$f.fail"; return 1; fi
  el "downloaded $(basename "$f") $((got / 1000000)) MB in $(( $(date +%s) - t )) s"; touch "$f.done"
}
wait_dl() { local f=$MD/$(basename "$1"); while [ ! -f "$f.done" ] && [ ! -f "$f.fail" ]; do sleep 10; done; [ -f "$f.done" ]; }
M() { echo "$MD/$(basename "$1")"; }

# ---- downloads run while the benchmark and llama.cpp build
( dl "$Q4H/$ENGRAM"; dl "$Q4H/$Q2" ) > "$W/download_qwen4.log" 2>&1 &
( dl "$B4"; dl "$B9"; dl "$F4" ) > "$W/download_small.log" 2>&1 &

# ---- capability benchmark at its pinned commit (public repo) + graders
CAP=/tmp/g0-cap; CACHE=/tmp/g0-cap-cache; PRIV=$W/private; OUT=$W/core; OUTT=$W/think
mkdir -p "$PRIV" "$OUT" "$OUTT" "$CACHE"
[ -n "${RESUME_DIR:-}" ] && [ -d "$RESUME_DIR/private" ] && { cp -n "$RESUME_DIR"/private/gen_*.jsonl "$PRIV"/ 2>/dev/null; el "resumed replies from $RESUME_DIR"; }
if [ -n "${CAP_DIR:-}" ]; then cp -r "$CAP_DIR" "$CAP"
else
  for t in 1 2 3; do rm -rf /tmp/g0-repo; mkdir -p /tmp/g0-repo && git -C /tmp/g0-repo init -q \
    && git -C /tmp/g0-repo fetch -q --depth 1 https://github.com/GeneralKnowledge/1060 $CAP_SHA && break; sleep $((t * 15)); done
  git -C /tmp/g0-repo checkout -q FETCH_HEAD -- experiments/capability || { el "FATAL: capability code fetch failed"; exit 1; }
  rm -rf "$CAP"; cp -r /tmp/g0-repo/experiments/capability "$CAP"
fi
# Python env for the graders, tried in order (all logged to pip.log):
#   1 a venv with its own pip (run_capability.sh's way: some system pips cannot build langdetect)
#   2 a venv without pip that sees the system pip (--system-site-packages; Kaggle v11's ensurepip failed in 1)
#   3 a venv without pip + get-pip.py
#   4 the system python with the packages in a --target dir on PYTHONPATH
PKGS=(pyarrow sympy==1.14.0 nltk==3.9.2 langdetect==1.0.9 immutabledict==4.2.2 absl-py==2.3.1 numpy gguf)
VENV=/tmp/g0-venv; PY=; : > "$W/pip.log"
pyenv() {
  local r
  for r in 1 2 3; do
    rm -rf $VENV; echo "== python env route $r"
    case $r in
      1) python3 -m venv $VENV || continue ;;
      2) python3 -m venv --without-pip --system-site-packages $VENV && $VENV/bin/python -m pip --version || continue ;;
      3) python3 -m venv --without-pip $VENV && curl -sSfL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py \
           && $VENV/bin/python /tmp/get-pip.py -q || continue ;;
    esac
    $VENV/bin/python -m pip install -q "${PKGS[@]}" && { PY=$VENV/bin/python; return 0; }
  done
  rm -rf $VENV; echo "== python env route 4"
  python3 -m pip install -q --target /tmp/g0-pylib "${PKGS[@]}" \
    && { export PYTHONPATH=/tmp/g0-pylib${PYTHONPATH:+:$PYTHONPATH}; PY=python3; return 0; }
  return 1
}
if [ -x $VENV/bin/python ] && $VENV/bin/python -c 'import sympy, gguf, langdetect' 2>/dev/null; then PY=$VENV/bin/python
else pyenv >> "$W/pip.log" 2>&1; [ -n "$PY" ] || { tail -15 "$W/pip.log"; el "FATAL: python env (pip.log)"; exit 1; }; fi
$PY -c 'import sympy, nltk, langdetect, gguf, numpy, pyarrow' >> "$W/pip.log" 2>&1 || { tail -5 "$W/pip.log"; el "FATAL: python packages missing (pip.log)"; exit 1; }
el "python env: $PY"
$PY -c "import nltk; nltk.download('punkt_tab', quiet=True)" > /dev/null 2>&1
$PY "$CAP/build_bench.py" --cache "$CACHE" > "$W/build_bench.log" 2>&1 || { tail -5 "$W/build_bench.log"; el "FATAL: benchmark items differ or download failed"; exit 1; }
tail -2 "$W/build_bench.log"
export CAP_IFEVAL_DIR="$CACHE/ifeval_code"
$PY "$CAP/selftest.py" --cache "$CACHE" > "$W/selftest.log" 2>&1 || { tail -12 "$W/selftest.log"; el "FATAL: grader self-test"; exit 1; }
tail -3 "$W/selftest.log"
EV() { $PY "$CAP/eval_capability.py" "$@"; }

# ---- llama.cpp builds: stock (newest release with Qwen4) then the PrismML fork, one at a time (4 vCPUs)
CUDALIB=/tmp/cudalib; mkdir -p $CUDALIB
for f in /usr/local/cuda/lib64/stubs/libcuda.so /usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so \
         $(ldconfig -p 2>/dev/null | awk '/libcuda\.so(\.1)? /{print $NF}') /usr/local/nvidia/lib64/libcuda.so.1; do
  [ -e "$f" ] && { ln -sf "$f" $CUDALIB/libcuda.so; break; }; done
cbuild() {   # cbuild DIR LOGTAG: cmake + build llama-server for sm_75
  cmake -S "$1" -B "$1/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release \
        -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_LIBRARY_PATH=$CUDALIB > "$W/cmake_$2.log" 2>&1 \
  && LIBRARY_PATH=$CUDALIB${LIBRARY_PATH:+:$LIBRARY_PATH} cmake --build "$1/build" -j"$(nproc)" --target llama-server $3 \
        > "$W/build_$2.log" 2>&1
}
STOCK=/tmp/g0-llama; FORK=/tmp/g0-prism
build_all() {
  if [ -n "$DRY" ]; then mkdir -p $STOCK/build/bin $FORK/build/bin; touch $W/stock.done $W/fork.done; return; fi
  REL=$(curl -sf https://api.github.com/repos/ggml-org/llama.cpp/releases/latest | python3 -c 'import json,sys
d=json.load(sys.stdin); print(d["tag_name"] if d.get("published_at","")>="2026-12-04" else "")' 2>/dev/null)
  for t in 1 2 3; do rm -rf $STOCK; git -c advice.detachedHead=false clone -q --depth 1 ${REL:+--branch "$REL"} \
      https://github.com/ggml-org/llama.cpp $STOCK && break; sleep $((t * 15)); done
  cbuild $STOCK stock llama-imatrix && { git -C $STOCK describe --tags --always > $W/stock_version.txt; echo STOCK_OK; } || el "stock llama.cpp build failed"
  touch $W/stock.done
  for t in 1 2 3; do rm -rf $FORK; mkdir -p $FORK && git -C $FORK init -q \
      && git -C $FORK fetch -q --depth 1 https://github.com/PrismML-Eng/llama.cpp $FORK_SHA && git -C $FORK checkout -q FETCH_HEAD && break
    sleep $((t * 15)); done
  cbuild $FORK fork && echo FORK_OK || el "PrismML fork build failed"
  touch $W/fork.done
}
build_all > "$W/builds.log" 2>&1 &
wait_build() { while [ ! -e "$W/$1.done" ]; do sleep 15; done; [ -n "$DRY" ] || [ -x "$2/build/bin/llama-server" ]; }

# ---- one arm = one server + one eval run
SERVER_BIN=${SERVER_BIN:-}   # DRY: a fake server command
serve_eval() {   # serve_eval ARM GPUS PORT BIN MODEL OUTDIR "EVAL ARGS" -- extra server args
  local arm=$1 gpus=$2 port=$3 bin=$4 model=$5 out=$6 eargs=$7; shift 8
  local url=http://127.0.0.1:$port log=$W/server_$arm.log sp ok=
  el "== $arm on GPU $gpus: $(basename "$model")"
  if [ -n "$DRY" ]; then python3 "$SRC/fake_server.py" --port "$port" > "$log" 2>&1 & sp=$!
  else CUDA_VISIBLE_DEVICES=$gpus "$bin" -m "$model" --port "$port" -ngl 99 -c $CTX -np $NP --jinja "$@" > "$log" 2>&1 & sp=$!
  fi
  local t=$(date +%s)
  for i in $(seq 1 900); do curl -sf "$url/health" > /dev/null && { ok=1; break; }; kill -0 $sp 2>/dev/null || break; sleep 1; done
  echo "$arm load_s $(( $(date +%s) - t ))" >> "$W/loads.txt"
  if [ -z "$ok" ]; then el "$arm: server did not start"; tail -15 "$log"; kill $sp 2>/dev/null; wait $sp 2>/dev/null; return 1; fi
  CUDA_VISIBLE_DEVICES=$gpus nvidia-smi --query-gpu=index,memory.used --format=csv,noheader > "$W/vram_$arm.txt" 2>/dev/null
  # shellcheck disable=SC2086
  EV run --url "$url" --arm "$arm" --items "$CACHE/items" --tier core --private "$PRIV" --out "$out" --np $NP $eargs \
      --note "llama-server ($(basename "$(dirname "$(dirname "$(dirname "$bin")")")")) -np $NP -c $CTX" \
      > "$W/eval_$arm.log" 2>&1 || el "$arm: eval failed (eval_$arm.log)"
  tail -2 "$W/eval_$arm.log"
  [ -n "${AFTER:-}" ] && { eval "$AFTER"; }
  kill $sp 2>/dev/null; wait $sp 2>/dev/null; sleep 3
}
FID=$W/fidelity; mkdir -p "$FID"
export PYTHONPATH=$CAP${PYTHONPATH:+:$PYTHONPATH}

experts() {   # llama-imatrix per task group on the dev replies -> expert_stats (counts per expert per layer)
  local E=$W/experts; mkdir -p $E
  $PY "$SRC/make_calib.py" "$PRIV/gen_T-iq2-dev.jsonl" "$CACHE/items" $E/calib > $E/make_calib.log 2>&1 || { el "make_calib failed"; return; }
  cat $E/make_calib.log
  local IM=$STOCK/build/bin/llama-imatrix fmt=() args=()
  if [ -z "$DRY" ]; then
    [ -x $IM ] || { el "no llama-imatrix binary"; return; }
    $IM --help 2>&1 | grep -q -- --output-format && fmt=(--output-format gguf)
    $IM --help 2>&1 | grep -q -- --parse-special && args+=(--parse-special)
  fi
  local ok=()
  for g in maths code stem knowledge; do
    [ -s $E/calib/$g.txt ] || continue
    if [ -n "$DRY" ]; then $PY - "$E/im_$g.gguf" <<'PYX'
import sys, numpy as np, gguf
w = gguf.GGUFWriter(sys.argv[1], "imatrix"); r = np.random.default_rng(len(sys.argv[1]))
for L in range(40):
    w.add_tensor(f"blk.{L}.ffn_gate_up_exps.weight.in_sum2", r.random((256, 64)).astype(np.float32))
    w.add_tensor(f"blk.{L}.ffn_gate_up_exps.weight.counts", (r.dirichlet(np.full(256, .3)) * 8e3).astype(np.float32).reshape(256, 1))
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
PYX
    else
      local t=$(date +%s)
      CUDA_VISIBLE_DEVICES=0 timeout 1800 $IM -m "$(M "$Q4H/$Q2")" -f $E/calib/$g.txt -o $E/im_$g.gguf "${fmt[@]}" "${args[@]}" \
        -ngl 99 -c 512 -b 512 -ot per_layer_token_embd=CPU > $E/imatrix_$g.log 2>&1 || { el "imatrix $g failed"; tail -5 $E/imatrix_$g.log; }
      el "imatrix $g $(( $(date +%s) - t )) s"
    fi
    [ -s $E/im_$g.gguf ] && ok+=("$g=$E/im_$g.gguf")
  done
  [ ${#ok[@]} -gt 0 ] && $PY "$SRC/expert_stats.py" $E "${ok[@]}" > $E/expert_stats.log 2>&1 || el "expert_stats failed or no imatrix (see experts/)"
  tail -3 $E/expert_stats.log 2>/dev/null
}
lane0() {   # Qwen4 2-bit on GPU 0
  wait_dl "$Q4H/$ENGRAM" && wait_dl "$Q4H/$Q2" && wait_build stock $STOCK || { el "SKIP T-iq2: download/build failed"; return; }
  local OT=(-ot per_layer_token_embd=CPU)
  AFTER="$PY $SRC/fidelity.py dump --url http://127.0.0.1:8301 --items $CACHE/items --out $FID/dump_iq2.jsonl > $W/fidelity_dump.log 2>&1 || el 'fidelity dump failed'" \
    serve_eval T-iq2 0 8301 $STOCK/build/bin/llama-server "$(M "$Q4H/$Q2")" "$OUT" "" -- "${OT[@]}"
  # expert routing statistics on DEV replies (C2 groundwork)
  serve_eval T-iq2-dev 0 8301 $STOCK/build/bin/llama-server "$(M "$Q4H/$Q2")" "$W/dev" \
    "--tier dev --tasks gsm8k,math500,mbppplus,mmlupro_stem,mmlupro_know,trivia" -- "${OT[@]}"
  experts
  # C1: PLE removed exactly (n-gram table zeroed in a sparse copy of the second shard)
  local C1D=$MD/c1; mkdir -p $C1D
  ln -sf "$(M "$Q4H/$Q2")" "$C1D/$(basename "$Q2")"
  if [ -n "$DRY" ] || $PY "$SRC/zero_engram.py" "$(M "$Q4H/$ENGRAM")" "$C1D/$(basename "$ENGRAM")" > "$W/zero_engram.log" 2>&1; then
    serve_eval C1-noPLE 0 8301 $STOCK/build/bin/llama-server "$C1D/$(basename "$Q2")" "$OUT" "" -- "${OT[@]}"
  else el "SKIP C1-noPLE: zero_engram failed"; tail -5 "$W/zero_engram.log"; fi
  rm -f "$C1D/$(basename "$ENGRAM")"
  if [ "$(left)" -gt 300 ]; then
    serve_eval T-iq2-think 0 8301 $STOCK/build/bin/llama-server "$(M "$Q4H/$Q2")" "$OUTT" "--think --tasks $THINK_TASKS" -- "${OT[@]}"
  else el "SKIP T-iq2-think: $(left) min left"; fi
}
c2() {   # direct-compression C2: Qwen4 IQ2 with routed experts pruned (slice of the GGUF, no requantising), GPU 1
  # keep lists from cloud-CPU activation stats on dev items (experiments/distil-q4/direct/DIRECT.md section 2c)
  wait_dl "$Q4H/$ENGRAM" && wait_dl "$Q4H/$Q2" && wait_build stock $STOCK || { el "SKIP C2: download/build failed"; return; }
  local arm d
  for arm in G192 CM128 CM96; do
    [ "$(left)" -gt 240 ] || { el "SKIP C2-$arm: $(left) min left"; continue; }
    d=$MD/c2-$arm; rm -rf "$d"; mkdir -p "$d"
    if [ -n "$DRY" ]; then echo dry > "$d/$(basename "$Q2")"
    elif ! $PY "$SRC/c2_prune.py" "$(M "$Q4H/$Q2")" "$SRC/c2_keep_$arm.json" "$d" > "$W/c2_prune_$arm.log" 2>&1; then
      el "C2-$arm: prune failed"; tail -5 "$W/c2_prune_$arm.log"; rm -rf "$d"; continue
    fi
    serve_eval C2-$arm 1 8302 $STOCK/build/bin/llama-server "$d/$(basename "$Q2")" "$OUT" "" -- -ot per_layer_token_embd=CPU
    rm -rf "$d"
  done
}
lane1() {   # Bonsai students + Qwen3.5-4B on GPU 1
  if wait_dl "$B4" && wait_build fork $FORK; then
    serve_eval K4 1 8302 $FORK/build/bin/llama-server "$(M "$B4")" "$OUT" "" --
  else el "SKIP K4: download/fork build failed"; fi
  if wait_dl "$B9" && wait_build fork $FORK; then
    serve_eval K9 1 8302 $FORK/build/bin/llama-server "$(M "$B9")" "$OUT" "" --
  else el "SKIP K9"; fi
  if wait_dl "$F4" && wait_build stock $STOCK; then
    serve_eval F4 1 8302 $STOCK/build/bin/llama-server "$(M "$F4")" "$OUT" "" --
  else el "SKIP F4"; fi
  c2
  if [ "$(left)" -gt 240 ] && [ -f "$(M "$B4")" ] && wait_build fork $FORK; then
    serve_eval K4-think 1 8302 $FORK/build/bin/llama-server "$(M "$B4")" "$OUTT" "--think --tasks $THINK_TASKS" --
  else el "SKIP K4-think: $(left) min left"; fi
}
lane0 > "$W/lane0.log" 2>&1 & L0=$!
lane1 > "$W/lane1.log" 2>&1 & L1=$!
wait $L0; el "lane 0 done"; cat "$W/lane0.log" | grep -E '^\[|arm|SKIP' | tail -8
wait $L1; el "lane 1 done"; grep -E '^\[|SKIP' "$W/lane1.log" | tail -8
# the 4-bit teacher needs the 2-bit file's disk space (lane 1's C2 arms prune from it, so only now); engram shared
rm -f "$(M "$Q4H/$Q2")"
if [ "$(left)" -gt 120 ]; then
  dl "$Q4H/$Q4" > "$W/download_q4.log" 2>&1
  ln -sf "$(M "$Q4H/$ENGRAM")" "$MD/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
  if [ -f "$(M "$Q4H/$Q4").done" ]; then
    AFTER="[ -s $FID/dump_iq2.jsonl ] && $PY $SRC/fidelity.py score --url http://127.0.0.1:8303 --dump $FID/dump_iq2.jsonl --out $FID/score_q4.jsonl > $W/fidelity_score.log 2>&1 || el 'fidelity score failed or skipped'" \
      serve_eval T-q4 0,1 8303 $STOCK/build/bin/llama-server "$(M "$Q4H/$Q4")" "$OUT" "" -- -ot per_layer_token_embd=CPU -sm layer
  else el "SKIP T-q4: download failed"; fi
else el "SKIP T-q4: $(left) min left"; fi

# ---- report
EV summarize --out "$OUT" --ref K4 > /dev/null 2>&1
[ -n "$(ls "$OUTT"/graded_*.jsonl 2>/dev/null)" ] && EV summarize --out "$OUTT" --ref K4-think > /dev/null 2>&1
[ -s "$FID/score_q4.jsonl" ] && $PY "$SRC/fidelity.py" report --dump "$FID/dump_iq2.jsonl" --score "$FID/score_q4.jsonl" \
  --json "$FID/fidelity.json" > /dev/null
$PY "$SRC/g0_report.py" "$W" > "$W/REPORT.md"; cat "$W/REPORT.md"
el "all done"
