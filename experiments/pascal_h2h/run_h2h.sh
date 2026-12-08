#!/bin/bash
# run_h2h.sh - controlled head-to-head on the laptop's GTX 1060 Max-Q (user request 2026-12-08 19:22Z, thread
# "Study llama-cpp-pascal for missed ideas"): joris-sta/llama-cpp-pascal (patches on spiritbuun/buun-llama-cpp)
# vs our no-CUDA engine (bonsai_serve), same model files, same GPU. A comparison, not a port.
#
#   build   clone buun at BASE, git am patches 0001-0004 of llama-cpp-pascal at PASCAL_COMMIT (0005 = server
#           retention, does not apply at any base we found and is not needed here), cmake with their Pascal flags.
#           + cuda120-compat.patch / cuda120-compat2.patch (the laptop's CUDA 12.0 declares several bf16 intrinsics
#           for sm_80+ device code only; FLA cubin symbols moved out of an anonymous namespace). A configured tree
#           from an earlier attempt is reused (only the compat patches are added; make rebuilds what they touch).
#           make -k: a failing build lists every error at once. Skipped when $WORK/buun/build-pascal/bin/llama-bench exists (FORCE_BUILD=1 rebuilds). ~35-50 min at -j2.
#   tests   their numerical tests: test-ptq1-pascal, test-gdn-chunk-pascal, test-turbo3-native
#   fit     llama-fit-params (no weights loaded): GPU layers at ctx 5376 with f16 KV (the layer count every 27B
#           llama-bench / perplexity run uses), and the largest context per KV type with ALL layers on the GPU
#           and with that layer count. Estimates from their allocator, not runs.
#   theirs  llama-bench, 27B (and 9B if its GGUF loads): pp1024 + tg128 at depth 0/4096 (27B; 9B 0/1024, f16 KV), their
#           kernels ON (defaults) vs OFF (PTQ1 GEMV/MMQ + GDN toggles off = the base fork's paths);
#           tg64 at depth 0/4096/16384 with turbo3 KV and 0/4096/8192 with q8_0 KV (capacity is NOT speed)
#   ours    ptq1_cost.py (bonsai_serve defaults, config dyn): 27B 3 short prompts + a 1024-token prompt, then a
#           4096-token prompt (decode at depth); 9B PTQ1_0 the same with 1024; bonsai_serve max_ctx auto (27B, 9B)
#   kld     27B quality of their paths vs their own f16-KV defaults (llama-perplexity, ctx 1024 x 4 chunks,
#           repository text): MMQ off (is their prompt kernel output-identical?), q8_0 KV, turbo4 KV, turbo3 KV
# About 1.5 h with the build (~45 min at -j2), ~55 min without (PARTS without build).
# Follow-up parts (not default): ours27k (27B decode at depth only), kld9 (9B quality incl. their MMQ on/off identity).
# Env: PARTS ("build tests fit theirs ours kld"), MD, WORK (~/h2h), OUT, JOBS (2), M27, M9, R (llama-bench reps, 2).
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
ENG="$REPO/experiments/llmasm/bonsai"; LB="$REPO/experiments/littlebit"
MD=${MD:-$HOME/1060/models}; WORK=${WORK:-$HOME/h2h}; JOBS=${JOBS:-2}; R=${R:-2}; FORCE=${FORCE:-}
OUT=${OUT:-$WORK/runs/$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"
PARTS=${PARTS:-"build tests fit theirs ours kld"}
BUUN_URL=https://github.com/spiritbuun/buun-llama-cpp; BASE=a1097d29911d51e8a10302bdbc362234e34caf34
PASCAL_URL=https://github.com/joris-sta/llama-cpp-pascal; PASCAL_COMMIT=2c106ec878efa05c086b2309515c7ac2190df2bb
NVCC=${NVCC:-/usr/lib/nvidia-cuda-toolkit/bin/nvcc}; HOSTCXX=${HOSTCXX:-g++-12}
M27=${M27:-$(ls $MD/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v repack | head -1)}
M9=${M9:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
SRC=$WORK/buun; BLD=$SRC/build-pascal; BIN=$BLD/bin
exec > >(tee -a "$OUT/run.log") 2>&1
has() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
FAILS=0; fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
S="$OUT/SUMMARY.md"; sec() { echo; echo "## $*"; } >> "$S"
. "$ENG/gpu_wait.sh"; . "$ENG/sysmon.sh"
echo "== run_h2h.sh $(date -u +%FT%TZ) git $(git -C "$REPO" rev-parse --short HEAD); parts: $PARTS; out $OUT"
{ echo "# Head-to-head: llama-cpp-pascal vs our engine on the GTX 1060 Max-Q ($(date -u +%FT%TZ))"
  echo; echo "- ours: GeneralKnowledge/1060 $(git -C "$REPO" rev-parse --short HEAD) (bonsai_serve defaults)"
  echo "- theirs: $BUUN_URL @ $BASE + $PASCAL_URL @ $PASCAL_COMMIT patches 0001-0004"
  echo "- nvcc: $($NVCC --version 2>/dev/null | tail -1); host: $($HOSTCXX --version | head -1); driver: $(nvidia-smi --query-gpu=driver_version,name --format=csv,noheader 2>/dev/null)"
  echo "- 27B: $(basename "$M27") ($(stat -c %s "$M27" 2>/dev/null) B); 9B: $(basename "$M9") ($(stat -c %s "$M9" 2>/dev/null) B)"
  echo "- RAM: $(awk '/MemTotal/{print int($2/1024)" MiB"}' /proc/meminfo)"; } > "$S"
[ -f "$M27" ] || { fail "no 27B PTQ1_0 GGUF in $MD"; }
sysmon_start "$OUT/sysmon.log"
nvidia-smi --query-gpu=timestamp,memory.used,temperature.gpu,clocks.sm,clocks.mem,power.draw --format=csv -l 2 > "$OUT/gpu.csv" 2>/dev/null & SMI=$!
trap 'kill $SMI 2>/dev/null; sysmon_stop' EXIT
mark() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/phases.txt"; }   # phase marks to line up with gpu.csv

# ---------------- build ----------------
if has build; then
  if [ -x "$BIN/llama-bench" ] && [ -z "${FORCE_BUILD:-}" ]; then echo "build: reusing $BIN"
  else
    mark "build start"
    applyp() {   # apply a compat patch unless already applied (keeps file times, so make rebuilds only what it touches)
      if git -C "$SRC" apply -R --check "$1" 2>/dev/null; then echo "already applied: $(basename "$1")"
      else git -C "$SRC" apply "$1" || { fail "compat patch $(basename "$1")"; exit 99; }; fi; }
    if [ -f "$BLD/CMakeCache.txt" ] && git -C "$SRC" log --format=%s -6 | grep -q "per-layer q8_0 cache pinning" && [ -z "${FORCE_BUILD:-}" ]; then
      echo "build: incremental (patched tree and configured build dir from an earlier attempt)"
      applyp "$HERE/cuda120-compat.patch"; applyp "$HERE/cuda120-compat2.patch"
    else
      [ -d "$SRC/.git" ] || git clone -q --filter=blob:none "$BUUN_URL" "$SRC" || { fail "clone buun"; exit 99; }
      [ -d "$WORK/pascal/.git" ] || git clone -q "$PASCAL_URL" "$WORK/pascal" || { fail "clone llama-cpp-pascal"; exit 99; }
      git -C "$WORK/pascal" fetch -q origin && git -C "$WORK/pascal" checkout -q "$PASCAL_COMMIT" || { fail "pascal commit"; exit 99; }
      ( cd "$SRC" && git am --abort >/dev/null 2>&1; git fetch -q origin && git checkout -q -f -B h2h "$BASE" &&
        git -c user.name=h2h -c user.email=h2h@localhost am -q --3way "$WORK"/pascal/patches/000[1-4]*.patch &&
        git apply "$HERE/cuda120-compat.patch" ) || { fail "patches do not apply"; exit 99; }
      rm -rf "$BLD"
      CUDACXX=$NVCC CUDAHOSTCXX=$HOSTCXX cmake -S "$SRC" -B "$BLD" -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER=$NVCC \
        -DCMAKE_CUDA_HOST_COMPILER=$HOSTCXX -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA_FA=ON -DGGML_CUDA_TURBO_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF \
        '-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16' -DLLAMA_CURL=OFF > "$OUT/cmake.log" 2>&1 || { tail -30 "$OUT/cmake.log"; fail "cmake"; exit 99; }
      applyp "$HERE/cuda120-compat2.patch"
    fi
    ( time cmake --build "$BLD" -j "$JOBS" --target llama-bench llama-perplexity llama-fit-params \
        test-turbo3-native test-ptq1-pascal test-gdn-chunk-pascal -- -k ) > "$OUT/build.log" 2>&1 ||
      { grep -E "error|Error" "$OUT/build.log" | sort | uniq -c | sort -rn | head -40; fail "build"; exit 99; }
    mark "build end"
  fi
  { sec "Build"; echo "- tree: $(git -C "$SRC" log --oneline -5 | tr '\n' ';')"
    echo "- cmake: -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA=ON -DGGML_CUDA_TURBO_FA=ON -DGGML_CUDA_FA_ALL_QUANTS=OFF -DGGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;f16-f16;bf16-bf16', nvcc $NVCC, host $HOSTCXX, -j $JOBS"
    echo "- build time: $(grep -E '^real' "$OUT/build.log" 2>/dev/null || echo reused)"; } >> "$S"
fi
[ -x "$BIN/llama-bench" ] || { fail "no llama-bench in $BIN"; }

# ---------------- their numerical tests ----------------
if has tests && [ -x "$BIN/test-ptq1-pascal" ]; then
  gpu_wait; mark "tests"
  sec "Their numerical tests"; echo '```' >> "$S"
  for t in test-ptq1-pascal test-gdn-chunk-pascal test-turbo3-native; do
    timeout 1200 "$BIN/$t" > "$OUT/$t.log" 2>&1; rc=$?
    echo "$t exit $rc: $(tail -2 "$OUT/$t.log" | tr '\n' ' ' | cut -c1-200)" >> "$S"
    [ $rc = 0 ] || fail "$t exit $rc"
  done; echo '```' >> "$S"
fi

# ---------------- fit (memory estimates, no weights loaded) ----------------
FITC=5376
fitp() { timeout 600 "$BIN/llama-fit-params" -m "$1" -fa on -fitt 64 -fitc 512 -t 6 "${@:2}" 2> "$OUT/fit_$(date +%s%N).log" | grep -E '^-c ' | tail -1; }
NGL27=""; NGL9=99
if [ -x "$BIN/llama-fit-params" ] && { has fit || has theirs || has kld; }; then
  gpu_wait; mark "fit"
  r=$(fitp "$M27" -c $FITC -ctk f16 -ctv f16); NGL27=$(echo "$r" | grep -oE -- '-ngl [0-9]+' | awk '{print $2}')
  echo "fit 27B f16 c$FITC -> '$r'"
  if has fit; then
    sec "Fit estimates (llama-fit-params, 64 MiB margin)"
    echo "27B layers on GPU at ctx $FITC, f16 KV: \`$r\` (the 27B has 65 layers incl. output; ngl >= 65 = all on GPU)" >> "$S"
    { echo; echo "| model | KV | max ctx, all layers on GPU | max ctx at ngl ${NGL27:-?} |"; echo "| --- | --- | --- | --- |"; } >> "$S"
    for kv in f16 q8_0 turbo4 turbo3; do
      a=$(fitp "$M27" -ngl 99 -ctk $kv -ctv $kv); b=$( [ -n "$NGL27" ] && fitp "$M27" -ngl "$NGL27" -ctk $kv -ctv $kv)
      echo "| 27B | $kv | ${a:-does not fit} | ${b:-does not fit} |" >> "$S"
    done
    if [ -f "$M9" ]; then for kv in f16 turbo3; do a=$(fitp "$M9" -ngl 99 -ctk $kv -ctv $kv); echo "| 9B | $kv | ${a:-does not fit} | |" >> "$S"; done; fi
  fi
fi
NGL27=${NGL27:-58}

# ---------------- theirs: llama-bench ----------------
OFF="GGML_CUDA_PTQ1_PASCAL_GEMV=off GGML_CUDA_PTQ1_PASCAL_MMQ=off GGML_CUDA_GDN_PASCAL=off GGML_CUDA_GDN_PASCAL_CHUNK=off"
lb() {   # name, env (or ""), args...
  local name=$1 envs=$2; shift 2
  gpu_wait; mark "llama-bench $name"
  env $envs timeout 3600 "$BIN/llama-bench" -t 6 -fa on -o md "$@" > "$OUT/lb_$name.md" 2> "$OUT/lb_$name.err"; local rc=$?
  { echo; echo "### $name ($envs)"; echo "\`llama-bench -t 6 -fa on $*\` exit $rc"; echo; grep -E '^\|' "$OUT/lb_$name.md"; } >> "$S"
  [ $rc = 0 ] || { fail "llama-bench $name exit $rc"; tail -5 "$OUT/lb_$name.err" | tee -a "$S"; }
}
if has theirs && [ -x "$BIN/llama-bench" ]; then
  sec "Theirs: llama-bench (ngl $NGL27 for every 27B run)"
  # ON/OFF in alternating order (clock / thermal drift)
  lb 27b_on  ""    -m "$M27" -ngl $NGL27 -ctk f16 -ctv f16 -p 1024 -n 128 -d 0,4096 -r $R
  lb 27b_off "$OFF" -m "$M27" -ngl $NGL27 -ctk f16 -ctv f16 -p 1024 -n 128 -d 0,4096 -r $R
  lb 27b_turbo3 "" -m "$M27" -ngl $NGL27 -ctk turbo3 -ctv turbo3 -p 0 -n 64 -d 0,4096,16384 -r 1
  lb 27b_q8_0   "" -m "$M27" -ngl $NGL27 -ctk q8_0 -ctv q8_0 -p 0 -n 64 -d 0,4096,8192 -r 1
  if [ -f "$M9" ]; then
    lb 9b_off "$OFF" -m "$M9" -ngl 99 -ctk f16 -ctv f16 -p 1024 -n 128 -d 0,1024 -r $R
    lb 9b_on  ""     -m "$M9" -ngl 99 -ctk f16 -ctv f16 -p 1024 -n 128 -d 0,1024 -r $R
  fi
fi

# ---------------- ours ----------------
if has ours; then
  gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_serve" "$ENG/bonsai_serve.c" -lm -lpthread || fail "bonsai_serve build"
  sec "Ours: bonsai_serve defaults (ptq1_cost.py config dyn; decode tok/s = median over prompts; per prompt in tok_s_all, prompt order: 3 short, then the long one)"
  run_ours() {   # tag model long ctx rounds
    gpu_wait; mark "ours $1"
    timeout 2400 python3 "$LB/ptq1_cost.py" --q2 "$2" --ptq1 "$2" --cubin "$ENG/bonsai_kernels.cubin" --configs dyn \
        --rounds "$5" --ngen 128 --long "$3" --ctx "$4" --out "$OUT/ours_$1" --json "$OUT/ours_$1.json" > "$OUT/ours_$1.txt" 2>&1 || fail "ours $1 exit $?"
    { echo; echo "### $1 (long prompt $3 tokens, ctx $4)"; echo '```'; sed -n '/^== end-to-end/,/^== GPU time/p' "$OUT/ours_$1.txt" | grep -v '^== GPU'
      grep -o '"tok_s_all": \[[^]]*\]' "$OUT/ours_$1.json" | tail -1; echo '```'; } >> "$S"
  }
  run_ours 27b_1k "$M27" 1024 4096 $R
  run_ours 27b_4k "$M27" 4096 5120 1
  [ -f "$M9" ] && run_ours 9b_1k "$M9" 1024 4096 $R
  for m in 27 9; do
    M=$([ $m = 27 ] && echo "$M27" || echo "$M9"); [ -f "$M" ] || continue
    gpu_wait; mark "ours max_ctx ${m}B"
    echo QUIT | timeout 900 "$ENG/bonsai_serve" "$M" "$ENG/bonsai_kernels.cubin" auto 2>&1 | tr '\r' '\n' > "$OUT/ours_auto_$m.log"
    echo "- ${m}B max_ctx auto (fp16 KV): $(grep -E 'max_ctx|VRAM' "$OUT/ours_auto_$m.log" | cut -c1-200 | tr '\n' ' ')" >> "$S"
  done
fi

# ---------------- kld (their quality, 27B) ----------------
if has kld && [ -x "$BIN/llama-perplexity" ]; then
  sec "Quality, 27B, vs their f16-KV defaults (llama-perplexity ctx 1024 x 4 chunks, ngl $NGL27, repository text)"
  CORP="$OUT/corpus.txt"
  find "$REPO/experiments/llmasm" "$REPO/docs" -name '*.md' 2>/dev/null | sort | xargs cat > "$CORP"
  echo "corpus: $(wc -c < "$CORP") bytes of the repository's markdown" >> "$S"
  BASEL="$WORK/kld_base.bin"; rm -f "$BASEL"
  ppl() {   # name env args...
    local name=$1 envs=$2; shift 2
    gpu_wait; mark "kld $name"
    env $envs timeout 3600 "$BIN/llama-perplexity" -m "$M27" -f "$CORP" -c 1024 --chunks 4 -b 1024 -ub 512 -ngl $NGL27 -fa on -t 6 "$@" > "$OUT/kld_$name.log" 2>&1 || fail "perplexity $name exit $?"
    { echo; echo "### $name ($envs $*)"; echo '```'
      grep -E 'Final estimate|Mean PPL|Mean +KLD|Maximum KLD|99\.9%  KLD|Median +KLD|Same top p|RMS' "$OUT/kld_$name.log" | head -12; echo '```'; } >> "$S"
  }
  ppl base "" -ctk f16 -ctv f16 --save-all-logits "$BASEL"
  if [ -s "$BASEL" ]; then
    K="--kl-divergence --kl-divergence-base $BASEL"
    ppl base_again "" -ctk f16 -ctv f16 $K        # run-to-run: should be exactly 0 if deterministic
    ppl mmq_off "GGML_CUDA_PTQ1_PASCAL_MMQ=off" -ctk f16 -ctv f16 $K
    ppl q8_0 "" -ctk q8_0 -ctv q8_0 $K
    ppl turbo4 "" -ctk turbo4 -ctv turbo4 $K
    ppl turbo3 "" -ctk turbo3 -ctv turbo3 $K
  fi
  rm -f "$BASEL"
fi
if has ours27k; then
  gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_serve" "$ENG/bonsai_serve.c" -lm -lpthread || fail "bonsai_serve build"
  sec "Ours: 27B decode after a 4096-token prompt (ctx 5120)"
  gpu_wait; mark "ours 27b_4k"
  timeout 2400 python3 "$LB/ptq1_cost.py" --q2 "$M27" --ptq1 "$M27" --cubin "$ENG/bonsai_kernels.cubin" --configs dyn \
      --rounds 1 --ngen 128 --long 4096 --ctx 5120 --out "$OUT/ours_27b_4k" --json "$OUT/ours_27b_4k.json" > "$OUT/ours_27b_4k.txt" 2>&1 || fail "ours 27b_4k exit $?"
  { echo '```'; sed -n '/^== end-to-end/,/^== GPU time/p' "$OUT/ours_27b_4k.txt" | grep -v '^== GPU'
    grep -o '"tok_s_all": \[[^]]*\]' "$OUT/ours_27b_4k.json" | tail -1; echo '```'; } >> "$S"
fi
if has kld9 && [ -x "$BIN/llama-perplexity" ] && [ -f "$M9" ]; then
  sec "Quality, 9B fully on GPU, vs their f16-KV defaults (llama-perplexity ctx 1024 x 4 chunks, repository text)"
  CORP="$OUT/corpus.txt"
  find "$REPO/experiments/llmasm" "$REPO/docs" -name '*.md' 2>/dev/null | sort | xargs cat > "$CORP"
  BASEL="$WORK/kld9_base.bin"; rm -f "$BASEL"
  ppl9() {
    local name=$1 envs=$2; shift 2
    gpu_wait; mark "kld9 $name"
    env $envs timeout 3600 "$BIN/llama-perplexity" -m "$M9" -f "$CORP" -c 1024 --chunks 4 -b 1024 -ub 512 -ngl 99 -fa on -t 6 "$@" > "$OUT/kld9_$name.log" 2>&1 || fail "perplexity 9B $name exit $?"
    { echo; echo "### $name ($envs $*)"; echo '```'
      grep -E 'Final estimate|Mean PPL|Mean +KLD|Maximum KLD|99\.9%  KLD|Median +KLD|Same top p|RMS' "$OUT/kld9_$name.log" | head -12; echo '```'; } >> "$S"
  }
  ppl9 base "" -ctk f16 -ctv f16 --save-all-logits "$BASEL"
  if [ -s "$BASEL" ]; then
    K="--kl-divergence --kl-divergence-base $BASEL"
    ppl9 base_again "" -ctk f16 -ctv f16 $K
    ppl9 mmq_off "GGML_CUDA_PTQ1_PASCAL_MMQ=off" -ctk f16 -ctv f16 $K
    ppl9 q8_0 "" -ctk q8_0 -ctv q8_0 $K
    ppl9 turbo3 "" -ctk turbo3 -ctv turbo3 $K
  fi
  rm -f "$BASEL"
fi
mark "end"
{ echo; echo "Peak GPU memory.used during the run: $(awk -F', ' 'NR>1{gsub(/ MiB/,"",$2); if($2+0>m)m=$2+0}END{print m" MiB"}' "$OUT/gpu.csv")"
  echo "Phase marks: $OUT/phases.txt (line up with gpu.csv)"; echo; echo "FAILS=$FAILS  out: $OUT"; } >> "$S"
cat "$S"
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo FAIL) ($FAILS failed; out $OUT)"
exit $FAILS
