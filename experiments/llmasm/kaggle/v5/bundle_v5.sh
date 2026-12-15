#!/bin/bash
# Kaggle T4 Research Bundle v5: one queued run, two lanes (one per T4), every experiment with its own status.
# Runs from the packed experiments/llmasm tree (run_kaggle.sh v5). kaggle/nvt.h (Turing) replaces pascal/nvp.h
# and the sm_75 cubins replace the sm_61 ones, so the 1060 scripts run unchanged.
#
#   GPU 0, model / correctness lane (tree: the packed tree; 27B steps in a copy, /tmp/llmasm-27b)
#     a_qwen3          Qwen3-0.6B ids + speed vs llama.cpp b12021 (also builds llama.cpp for every later step)
#     b_9b_bench       Bonsai-9B Q2_0 vs llama.cpp: decode (3 rounds x 3 runs), load (cold) separate, ids
#     c_9b_mtp         MTP drafting ND 1 / 2 / 2 + 32K draft vocab: ids vs one-token engine and llama.cpp
#     c_9b_mtp_langs   the same on code / French / Chinese prompts (acceptance, speed; ids must not change)
#     d_9b_drift       multi-position teacher-forced check: GPU x per layer at 6 positions vs fp32 + int8-emulated refs
#     d_9b_tie         first id split vs llama.cpp, judged by the fp32 reference (exact / near-tie / genuine)
#     e_27b_layers     Bonsai-27B Q2_0: token-0 per-layer check vs fp32 NumPy (token 0 only, says nothing on later positions)
#     e_27b_bench      Bonsai-27B vs llama.cpp: decode, load, greedy ids
#     e_27b_drift      27B multi-position teacher-forced check (its own greedy sequence from e_27b_bench)
#     e_27b_tie        27B first split vs llama.cpp, fp32 judge
#   GPU 1, performance / serving lane (tree: /tmp/llmasm-lane1)
#     f_tune           run_tune.sh: kernel audit (regs, occupancy, spills), tune_test (attention to 30K), q2/q8 bench
#                      (mat-vec rows per warp, columns, prefill GEMM tiles), tune_check A (correctness per toggle,
#                      exact / near-tie / genuine), B (old vs new paths incl. SV_ATT 1 vs 2, TTFT 512/2K/8K/16K/30K,
#                      interleaved, paired medians), C (kernel profiles), Q (MTP Q8 rows/warp 2/4/8, Q4_0 vs Q8_0
#                      MTP layer, acceptance per prompt), M (MTP pick, ND 2 and 1, 2K and 8K)
#     g_t4_knobs       engine env knob sweep for the T4 (decode + prefill), interleaved with the defaults
#     h_multi          1-4 agents on one GPU, staggered join, ring vs one-slot, ids vs alone, per-agent + total speed
#     i_serve          server suite (run_serve.sh, AGENT=0): engine checks, server vs llama-server, needles to 30K
#                      and 45K, prompt reuse, JSON, streaming, split arbiter
#   Then: manifest (git, tree hash, GPU / driver / clocks, NVRTC stamp, model sha256 + HF revisions, env),
#   report.py -> REPORT.md + results.json. All under /kaggle/working/v5 (written as the run goes).
# Env: ONLY (regex of experiment names to run; the rest are SKIPPED), DRY=1 (no GPU, no downloads, no commands:
#      checks the plan and every script's syntax, then builds the report from DRY statuses)
ROOT=$(cd "$(dirname "$0")/../.." && pwd); cd "$ROOT"
WK=/kaggle/working; [ -d $WK ] && [ -z "$DRY" ] || WK=${OUTDIR:-$ROOT/out}
export RES=$WK/v5; mkdir -p "$RES"
exec > >(tee "$RES/bundle.log") 2>&1
set -o pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID FORCE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
W=/tmp/k3; [ -n "$DRY" ] && W=$(mktemp -d); M=$W/models; mkdir -p $M
START=$(date +%s)
[ -z "$ONLY" ] && [ -s kaggle/v5/ONLY ] && ONLY=$(cat kaggle/v5/ONLY) && echo "resume run: ONLY=$ONLY"
export PLAN=${PLAN:-v8}   # v11: CCI gate (STA + variable-width tiles) + split classes, then the Qwen4 distillation G0 run on both T4s; v8 (default): port check of today's engine ideas on Turing; v7: wide passes + 16 GB autotune + 128K; v6: tensor-core prefill; v5: the full validation plan
stamp() { echo "[$(( $(date +%s) - START )) s] $*"; }
echo "== Kaggle bundle v5 $(date -u +%FT%TZ) root $ROOT results $RES${DRY:+ (DRY RUN)}"
cat kaggle/v5/GIT_INFO 2>/dev/null
nvidia-smi --query-gpu=index,name,driver_version,memory.total,clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader 2>/dev/null
df -h /tmp | tail -1; free -g | head -2; nproc

# --- v8: the sm_75 cubins are built here from the shipped sources (NVRTC 12.6 from pip, as build_sm75.sh does in the
#     cloud), because the merged engine's cubin (5.6 MB) does not fit Kaggle's 1 MB script limit
if { [ "$PLAN" = v8 ] || [ "$PLAN" = v11 ]; } && [ ! -s kaggle/bonsai_kernels_sm75.cubin ]; then
  [ -n "$DRY" ] && { echo "FATAL (dry run): no kaggle/*_sm75.cubin; run kaggle/build_sm75.sh first"; exit 1; }
  pip install -q nvidia-cuda-nvrtc-cu12==12.6.85 nvidia-cuda-runtime-cu12==12.6.77 2>&1 | tail -2
  ( cd kaggle && bash build_sm75.sh ) || { echo "FATAL: sm_75 cubin build failed"; exit 1; }
  grep -E 'nvrtc|cubin' kaggle/cubin_sm75.stamp
fi
# --- v8: the K/V-cache test texts come from the private dataset llmasm-kvq-corpus (run_kaggle.sh), not the script
if [ ! -s bonsai/kvq_corpus/prose.txt.xz ] && [ -d /kaggle/input ]; then
  f=$(find /kaggle/input -name prose.txt.xz 2>/dev/null | head -1)
  [ -n "$f" ] && mkdir -p bonsai/kvq_corpus && cp "$(dirname "$f")"/*.txt.xz bonsai/kvq_corpus/ && echo "kvq corpus from $(dirname "$f")" \
    || echo "WARNING: no kvq corpus under /kaggle/input: y_kvq will fail"
fi
# --- Turing in place of Pascal; sanity build of the engines (a broken build fails here, not 2 h in)
cp kaggle/nvt.h pascal/nvp.h
cp kaggle/qwen3_kernels_sm75.cubin pascal/qwen3_kernels.cubin; cp kaggle/test_kernels_sm75.cubin pascal/test_kernels.cubin
cp kaggle/bonsai_kernels_sm75.cubin bonsai/bonsai_kernels.cubin
( cd kaggle && cp ../pascal/{gguf_min.h,qwen3_pascal.c,detok.py,ref_generate.py,check_ref.py} ../bonsai/compare_ids.py . \
  && cp qwen3_kernels_sm75.cubin qwen3_kernels.cubin && cp test_kernels_sm75.cubin test_kernels.cubin )
CF="-O2 -Wall -Wno-unused-function"
for e in bonsai_pascal bonsai_serve q2_bench q8_bench tune_test; do
  gcc $CF -o bonsai/$e bonsai/$e.c -lm || { echo "FATAL: build of $e failed"; exit 1; }
done
python3 kaggle/spill_scan.py bonsai/bonsai_kernels.cubin | tail -2
# the runtime's own loader on every cubin, plus one launch descriptor per kernel (CPU only): catches load-time refusals
# such as v8's cbuf0 overflow before any experiment starts
gcc -O1 -Wall -Wno-unused-function -DRUNTIME='"nvp.h"' -Ipascal -o kaggle/load_check kaggle/load_check.c -lm \
  && kaggle/load_check bonsai/bonsai_kernels.cubin pascal/qwen3_kernels.cubin pascal/test_kernels.cubin | tail -4 \
  || { echo "FATAL: the runtime refuses a cubin (load_check)"; exit 1; }
python3 kaggle/spill_scan.py pascal/qwen3_kernels.cubin | tail -1
kaggle/v5/manifest.sh "$RES/manifest_start.json" "$ROOT"
python3 -c 'import json,sys; m=json.load(open(sys.argv[1])); s=m.get("cubin_stale_sources"); print("cubin sources stale vs stamp:", s or "none"); sys.exit(1 if s else 0)' "$RES/manifest_start.json" \
  || { echo "FATAL: the sm_75 cubins were built from other sources than the ones shipped (rerun kaggle/build_sm75.sh)"; exit 1; }

# --- downloads (background; each file also gets <file>.rev = Hugging Face repo@revision, for the manifest)
hf_get() {   # hf_get <author> <model-name substring> <file regex> <out>
  [ -s "$4" ] && return 0
  python3 - "$@" <<'PY'
import json, os, re, shutil, sys, time, urllib.request
author, sub, rx, out = sys.argv[1:]
for attempt in range(3):
    try:
        for m in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models?author={author}&search={sub}&limit=100", timeout=60)):
            info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{m['id']}", timeout=60))
            for s in info.get("siblings", []):
                if re.fullmatch(rx, s["rfilename"]):
                    rev = info.get("sha", "main")
                    url = f"https://huggingface.co/{m['id']}/resolve/{rev}/{s['rfilename']}"
                    print("downloading", url, flush=True); t = time.time()
                    with urllib.request.urlopen(url, timeout=600) as r, open(out + ".part", "wb") as f: shutil.copyfileobj(r, f, 1 << 24)
                    os.rename(out + ".part", out); open(out + ".rev", "w").write(f"{m['id']}@{rev}/{s['rfilename']}\n")
                    print(f"got {out}: {os.path.getsize(out) / 1e9:.2f} GB in {time.time() - t:.0f} s"); sys.exit(0)
        print(f"no file matching {rx} in {author}/*{sub}*"); sys.exit(1)
    except Exception as e:
        print(f"attempt {attempt + 1}: {e}", flush=True); time.sleep(30)
sys.exit(1)
PY
}
Q9=$M/Ternary-Bonsai-2-9B-Q2_0.gguf; MTPF=$M/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf; Q27=$M/Ternary-Bonsai-2-27B-Q2_0.gguf
if [ -z "$DRY" ]; then
  ( hf_get prism-ml Ternary-Bonsai-2-9B 'Ternary-Bonsai-2-9B-Q2_0\.gguf' $Q9
    hf_get prism-ml Ternary-Bonsai-2-9B '(.*/)?Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0\.gguf' $MTPF
    [ "$PLAN" = v5 ] && hf_get prism-ml Ternary-Bonsai-2-27B '(.*/)?Ternary-Bonsai-2-27B-Q2_0\.gguf' $Q27 ) > $RES/downloads.log 2>&1 &
else for f in $Q9 $MTPF $Q27; do echo dry > $f; done; fi
[ "$PLAN" = v5 ] || Q27=$W/none   # v6 does not use the 27B
need() {   # need MINUTES FILE...: wait for downloads; 1 if still missing
  local t=$1; shift
  for i in $(seq 1 $((t * 4))); do local ok=1; for f in "$@"; do [ -s "$f" ] || ok=0; done; [ $ok = 1 ] && return 0; sleep 15; done
  return 1
}

# --- lane trees, copied before anything runs (each lane builds its own binaries and writes its own run dirs)
L1=/tmp/llmasm-lane1; L27=/tmp/llmasm-27b; [ -n "$DRY" ] && { L1=$W/lane1; L27=$W/27b; }
rm -rf $L1 $L27; cp -r "$ROOT" $L1; cp -r "$ROOT" $L27
want() { [ -z "$ONLY" ] || [[ "$1" =~ $ONLY ]]; }
run() {   # run NAME TIMEOUT [ENV=..] -- CMD: exp unless ONLY excludes it
  want "$1" && exp "$@" || skip "$1" "not selected (ONLY=$ONLY)"
}
collect() { for d in "$@"; do [ -d "$TREE/bonsai/$d" ] && mkdir -p "$RES/$LANE/runs" && cp -r "$TREE/bonsai/$d" "$RES/$LANE/runs/" 2>/dev/null; done; }

# ================= GPU 1 lane: performance / serving =================
lane1_v5() {
  if need 60 $Q9 $MTPF; then
    run f_tune 9600 TC_TIMEOUT=8400 MODEL=$Q9 MTP=$MTPF PHASES=ABCQM LONG=512,8000,16000,30000 M_LONG=8000 CTX=32768 \
      -- bash bonsai/run_tune.sh
    collect tune_runs
    run g_t4_knobs 3600 MODEL=$Q9 OUT=$RES/gpu1/g_t4_knobs/out -- bash kaggle/t4_tune.sh
    run h_multi 3000 MODEL=$Q9 MTP=$MTPF -- bash bonsai/run_multi.sh
    collect multi_runs
    # the server suite compares against llama-server: wait for the GPU 0 lane's llama.cpp build
    for i in $(seq 1 240); do [ -e $W/llama.done ] && break; sleep 15; done
    local lb=(); [ -x $W/llama.cpp/build/bin/llama-server ] && lb=(LLAMA_BIN=$W/llama.cpp/build/bin) || lb=(SKIP_LLAMA=1)
    run i_serve 5400 MODEL=$Q9 MTP=$MTPF AGENT=0 PORT=8299 LPORT=8291 "${lb[@]}" -- bash bonsai/run_serve.sh
    collect serve_runs
  else
    for e in f_tune g_t4_knobs h_multi i_serve; do skip $e "9B / MTP download failed"; done
  fi
  echo done > $W/lane1.done
}
# ================= v5 GPU 0 lane: model / correctness =================
lane0_v5() {
run a_qwen3 3600 SKIP_REF=1 -- bash kaggle/v5/a_qwen3.sh
touch $W/llama.done
LB=(LLAMA_BIN=$W/llama.cpp/build/bin); [ -x $W/llama.cpp/build/bin/llama-server ] || [ -n "$DRY" ] || { LB=(SKIP_LLAMA=1); echo "llama.cpp build missing: comparisons skipped"; }
if need 60 $Q9; then
  run b_9b_bench 2400 MODEL=$Q9 ROUNDS=3 RUNS=3 "${LB[@]}" -- bash bonsai/bench_bonsai.sh
  if need 30 $MTPF; then
    run c_9b_mtp 2400 MODEL=$Q9 MTP=$MTPF CONFIGS="1:0 2:0 2:32768" RUNS=3 "${LB[@]}" -- bash bonsai/run_mtp.sh
    cp bonsai/mtp_base.log bonsai/mtp_llama.json "$RES/gpu0/c_9b_mtp/" 2>/dev/null
    run c_9b_mtp_langs 2400 MODEL=$Q9 MTP=$MTPF "${LB[@]}" -- bash bonsai/run_mtp_prompts.sh   # LLAMA_BIN: llama-tokenize for the prompts
  else skip c_9b_mtp "MTP download failed"; skip c_9b_mtp_langs "MTP download failed"; fi
  # both need c_9b_mtp's mtp_base.log (+ mtp_llama.json); they fail with "run run_mtp.sh first" otherwise
  run d_9b_drift 3600 MODEL=$Q9 THREADS=2 -- bash bonsai/drift_check.sh
  run d_9b_tie 2400 MODEL=$Q9 THREADS=2 -- bash bonsai/tie_check.sh
else for e in b_9b_bench c_9b_mtp c_9b_mtp_langs d_9b_drift d_9b_tie; do skip $e "9B download failed"; done; fi
if need 90 $Q27; then
  run e_27b_layers 3600 MODEL=$Q27 CHECK=1 OMP_NUM_THREADS=2 -- bash bonsai/run_27b.sh
  TREE=$L27
  run e_27b_bench 3000 MODEL=$Q27 ROUNDS=2 RUNS=3 "${LB[@]}" -- bash bonsai/bench_bonsai.sh
  # the 27B's own greedy sequence and llama.cpp's answer stand in for run_mtp.sh's files
  cp $L27/bonsai/bench_ours_1.log $L27/bonsai/mtp_base.log 2>/dev/null; cp $L27/bonsai/bench_llama_last.json $L27/bonsai/mtp_llama.json 2>/dev/null
  run e_27b_drift 4800 MODEL=$Q27 THREADS=2 -- bash bonsai/drift_check.sh
  run e_27b_tie 3600 MODEL=$Q27 THREADS=2 -- bash bonsai/tie_check.sh
  TREE=$ROOT
else for e in e_27b_layers e_27b_bench e_27b_drift e_27b_tie; do skip $e "27B download failed"; done; fi
}
# ================= v6: Turing tensor-core prefill + the v5 reruns =================
# GPU 1: t_q2bench (k_q2m16 vs k_q2g16w4 on every 9B tensor: bit-identity + time) -> t_tune (phase A: tensor-core
#        configs + Q8 MTP; T: TTFT A/B PF_MMA 1 and 2 vs dp4a at 2K/8K/16K/30K; Q: MTP Q4 vs Q8 with the fixed
#        q8_bench; C: profiles) -> i_serve (full server suite on the newest defaults)
# GPU 0: a_qwen3 (llama.cpp build) -> c_9b_mtp + c_9b_mtp_langs (fixed checker / tokenizer) -> i_serve_mma (server
#        half of the suite with BONSAI_PF_MMA=1: TTFT vs llama-server; only if t_q2bench found k_q2m16 bit-identical)
mma_ok() {   # 0 if GPU 1's q2_bench run found every tensor-core GEMM bit-identical to the dp4a one
  local f=$RES/gpu1/t_q2bench/log.txt
  for i in $(seq 1 240); do [ -f $RES/gpu1/t_q2bench/status.json ] && break; sleep 15; done
  [ -f "$f" ] && grep -q 'k_q2m16.*bit-identical to k_q2g16w4' "$f" && ! grep -qE 'k_q2m[0-9r]*[ ,].*(NOT bit-identical|BAD)' "$f"
}
lane1_v6() {
  if need 60 $Q9 $MTPF; then
    run t_q2bench 1800 -- bash -c 'cd bonsai && ./q2_bench "$0" bonsai_kernels.cubin' $Q9
    if mma_ok; then MM=(MMA=1); else MM=(); echo "tensor-core GEMM not bit-identical (or q2_bench failed): tune without it"; fi
    run t_tune 9600 TC_TIMEOUT=8400 MODEL=$Q9 MTP=$MTPF SKIP_TEST=1 SKIP_Q2=1 "${MM[@]}" PHASES=A${MM:+T}QC \
      A_ONLY='ALL NEW|tensor cores|MTP layer Q8' LONG=8000,16000,30000 M_LONG=8000 PROF_KEYS=new CTX=32768 -- bash bonsai/run_tune.sh
    collect tune_runs
    for i in $(seq 1 240); do [ -e $W/llama.done ] && break; sleep 15; done
    local lb=(); [ -x $W/llama.cpp/build/bin/llama-server ] && lb=(LLAMA_BIN=$W/llama.cpp/build/bin) || lb=(SKIP_LLAMA=1)
    run i_serve 5400 MODEL=$Q9 MTP=$MTPF AGENT=0 PORT=8299 LPORT=8291 "${lb[@]}" -- bash bonsai/run_serve.sh
    collect serve_runs
  else
    for e in t_q2bench t_tune i_serve; do skip $e "9B / MTP download failed"; done
  fi
}
lane0_v6() {
  run a_qwen3 3600 SKIP_REF=1 -- bash kaggle/v5/a_qwen3.sh
  touch $W/llama.done
  LB=(LLAMA_BIN=$W/llama.cpp/build/bin); [ -x $W/llama.cpp/build/bin/llama-server ] || [ -n "$DRY" ] || { LB=(SKIP_LLAMA=1); echo "llama.cpp build missing: comparisons skipped"; }
  if need 60 $Q9 $MTPF; then
    run c_9b_mtp 2400 MODEL=$Q9 MTP=$MTPF CONFIGS="1:0 2:0 2:32768" RUNS=3 "${LB[@]}" -- bash bonsai/run_mtp.sh
    run c_9b_mtp_langs 2400 MODEL=$Q9 MTP=$MTPF "${LB[@]}" -- bash bonsai/run_mtp_prompts.sh
    if [ -n "$DRY" ] || mma_ok; then
      run i_serve_mma 5400 BONSAI_PF_MMA=1 SERVER_ONLY=1 MODEL=$Q9 MTP=$MTPF AGENT=0 PORT=8399 LPORT=8391 "${LB[@]}" -- bash bonsai/run_serve.sh
      collect serve_runs
    else skip i_serve_mma "tensor-core GEMM not bit-identical in t_q2bench (or it failed)"; fi
  else for e in c_9b_mtp c_9b_mtp_langs i_serve_mma; do skip $e "9B / MTP download failed"; done; fi
}
# ---- v7 (default): wider tensor-core prompt passes + the autotuner on a 16 GB T4 + long contexts ----
lane1_v7() {
  if need 60 $Q9 $MTPF; then
    run t_q2bench 1800 -- bash -c 'cd bonsai && ./q2_bench "$0" bonsai_kernels.cubin' $Q9
    if mma_ok; then MM=(MMA=1); else MM=(); echo "tensor-core GEMM not bit-identical (or q2_bench failed): tune without it"; fi
    run t_tune 9600 TC_TIMEOUT=8400 MODEL=$Q9 MTP=$MTPF SKIP_TEST=1 SKIP_Q2=1 "${MM[@]}" PHASES=A${MM:+WT}C \
      A_ONLY='ALL NEW|tensor cores' LONG=8000,16000,30000 PROF_KEYS=new CTX=32768 -- bash bonsai/run_tune.sh
    collect tune_runs
    # full autotune (not quick) on 16 GB: context fit up to 128K, pass width 32/64, tensor cores, MTP Q4, agents
    # up to 16 with paged K/V at 16x32K and 8x64K; profile kept in the run dir (not the shared profile dir)
    run t_autotune 7800 QUICK=0 MODEL=$Q9 MTP=$MTPF BONSAI_PROFILE_DIR=$TREE/bonsai/autotune_runs/profiles \
      EXTRA="--max-ctx 131072 --fill 32768 --paged-configs 16:32768,16:16384,8:65536 --agent-counts 1,2,4,8,16" -- bash bonsai/run_autotune.sh
    collect autotune_runs
  else
    for e in t_q2bench t_tune t_autotune; do skip $e "9B / MTP download failed"; done
  fi
}
lane0_v7() {
  run a_qwen3 3600 SKIP_REF=1 -- bash kaggle/v5/a_qwen3.sh
  touch $W/llama.done
  LB=(LLAMA_BIN=$W/llama.cpp/build/bin); [ -x $W/llama.cpp/build/bin/llama-server ] || [ -n "$DRY" ] || { LB=(SKIP_LLAMA=1); echo "llama.cpp build missing: comparisons skipped"; }
  if need 60 $Q9 $MTPF; then
    # the server with 64-token tensor-core passes vs llama-server, then needles at 60K and 120K in a 128K context
    if [ -n "$DRY" ] || mma_ok; then
      run i_serve_wide 7200 BONSAI_PF_MMA=1 BONSAI_PREFILL=64 SERVER_ONLY=1 MODEL=$Q9 MTP=$MTPF AGENT=0 PORT=8399 LPORT=8391 \
        LONG_CTX=131072 LONG_NEEDLES="60000 120000" "${LB[@]}" -- bash bonsai/run_serve.sh
      collect serve_runs
    else skip i_serve_wide "tensor-core GEMM not bit-identical in t_q2bench (or it failed)"; fi
    run c_9b_mtp 2400 MODEL=$Q9 MTP=$MTPF CONFIGS="1:0 2:0" RUNS=3 "${LB[@]}" -- bash bonsai/run_mtp.sh
  else for e in i_serve_wide c_9b_mtp; do skip $e "9B / MTP download failed"; done; fi
}
# ---- v8 (default): port check (thread "Port our engine improvements to iPhone and T4", plan
#      /mnt/project-files/porting/plan.md). Today's engine line (gkdu7e + PR 32 PTQ1_0 + PR 33 K8/V4 + PR 36 activation
#      reuse + qoga3z/ic3som shared-tile attention) on Turing: which 1060 gains carry to another GPU generation.
#   setup  sm_75 cubins built here; 9B Q2_0 -> PTQ1_0 lossless repack (CPU); PrismML fork (llama.cpp with PTQ1_0 + MTP,
#          pinned) built for sm_75 next to stock llama.cpp b12021
#   GPU 0  a_qwen3 (stock llama.cpp build) -> w_table: head-to-head table vs the fork (plain, MTP 1/2, -np 4) and ours
#          (plain, ND 1/2, adaptive MTP, 4 agents, PTQ1_0 plain + adaptive MTP), TTFT 256 + 30K
#          -> x_27b: 27B PTQ1_0 ours vs fork, decode + load + ids -> y_kvq: K8/V4 vs fp16 at 64K and 120K (quality, speed)
#   GPU 1  r_ra_gate: PR 36 width-specialised activation reuse (kernel identity + RS 0/1/2 end to end)
#          -> s_scale: 8 and 16 agents (agent table, GEMM decode, ids vs alone) -> u_shatt: shared-tile attention
#          (kernel identity, 4/8/16 agents on one shared 64K context, SHATT 1 vs 0) -> t_q2bench + t_autotune (from v7)
# Checkpoints: every experiment's status.json + logs land in /kaggle/working as it finishes; a rerun of only what did
# not pass is ONLY='<names>' (run_kaggle.sh v8 with RESUME=out/llmasm-v8 builds that list from the last output).
hf_file() {   # hf_file <repo> <file> <out>: one file at the repo's current revision (+ <out>.rev)
  [ -s "$3" ] && return 0
  python3 - "$@" <<'PY'
import json, os, shutil, sys, time, urllib.request
repo, fn, out = sys.argv[1:]
for attempt in range(3):
    try:
        rev = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}", timeout=60)).get("sha", "main")
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{fn}"; print("downloading", url, flush=True); t = time.time()
        with urllib.request.urlopen(url, timeout=600) as r, open(out + ".part", "wb") as f: shutil.copyfileobj(r, f, 1 << 24)
        os.rename(out + ".part", out); open(out + ".rev", "w").write(f"{repo}@{rev}/{fn}\n")
        print(f"got {out}: {os.path.getsize(out) / 1e9:.2f} GB in {time.time() - t:.0f} s"); sys.exit(0)
    except Exception as e:
        print(f"attempt {attempt + 1}: {e}", flush=True); time.sleep(30)
sys.exit(1)
PY
}
FORK_SHA=cefef7c9d1415814ef2d00ca721ee1b8a6984d55   # PrismML-Eng/llama.cpp main on 2026-12-12 (the laptop's fork is d7b289683)
P9=$M/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf; Q27P=$M/Ternary-Bonsai-2-27B-PTQ1_0.gguf; FORKBIN=$W/prism/build/bin
v8_setup() {   # background: repack, 27B download, fork build (each leaves a .done / file the lanes wait for)
  if [ -n "$DRY" ]; then echo dry > $P9; echo dry > $Q27P; mkdir -p $FORKBIN; touch $W/fork.done; return; fi
  ( need 60 $Q9 && python3 littlebit/ternary_repack.py $Q9 $P9.tmp && python3 littlebit/ternary_repack.py --verify $Q9 $P9.tmp \
      && mv $P9.tmp $P9; ls -la $P9 ) > $RES/repack.log 2>&1 &
  hf_file prism-ml/Ternary-Bonsai-2-27B-gguf Ternary-Bonsai-2-27B-PTQ1_0.gguf $Q27P > $RES/download_27b.log 2>&1 &
  # waits for a_qwen3's llama.cpp build to finish first: two CUDA builds at once on 4 vCPUs pushed a_qwen3 past
  # its timeout in v9. a_qwen3 also sets up the libcuda link dir.
  ( for i in $(seq 1 360); do [ -e $W/cudalib/libcuda.so ] && { grep -qE 'LLAMA_BUILD_OK|rror' $W/llama_build.log 2>/dev/null || [ -e $W/llama.done ]; } && break; sleep 15; done
    cd $W && for t in 1 2 3; do rm -rf prism; mkdir prism && cd prism && git init -q \
        && git fetch -q --depth 1 https://github.com/PrismML-Eng/llama.cpp $FORK_SHA && git checkout -q FETCH_HEAD && cd .. && break
      cd $W; echo "fork fetch failed (try $t)"; sleep $((t * 15)); done
    cd $W/prism && git log -1 --format='prism fork %H %cd' \
      && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
           -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_LIBRARY_PATH=$W/cudalib >/dev/null \
      && cmake --build build -j"$(nproc)" --target llama-bench llama-tokenize llama-simple llama-server >/dev/null && echo FORK_BUILD_OK
    touch $W/fork.done ) > $RES/fork_build.log 2>&1 &
}
fork_ok() { for i in $(seq 1 480); do [ -e $W/fork.done ] && break; sleep 15; done; [ -n "$DRY" ] || [ -x $FORKBIN/llama-server ]; }
lane0_v8() {
  run a_qwen3 5400 SKIP_REF=1 -- bash kaggle/v5/a_qwen3.sh
  touch $W/llama.done
  if need 60 $Q9 $MTPF $P9 && fork_ok; then
    run w_table 6000 MODEL=$Q9 MODEL_PTQ1=$P9 MTP=$MTPF FORK=$FORKBIN ROUNDS=3 GEN=256 LONG=30000 PORT=8099 -- bash bonsai/run_table.sh
    collect table_runs
  else skip w_table "9B / MTP / repack / fork build missing (see repack.log, fork_build.log)"; fi
  if need 60 $Q27P && fork_ok; then
    TREE=$L27
    run x_27b 3600 MODEL=$Q27P ROUNDS=2 RUNS=3 LLAMA_BIN=$FORKBIN PORT=8188 -- bash bonsai/bench_bonsai.sh
    TREE=$ROOT
  else skip x_27b "27B PTQ1_0 download or fork build missing"; fi
  if need 10 $P9; then
    run y_kvq 9000 MODEL=$P9 STAGES="64 120" OUT=$RES/gpu0/y_kvq/out -- bash bonsai/run_kvq_long.sh
  else skip y_kvq "PTQ1_0 repack missing"; fi
}
lane1_v8() {
  if need 60 $P9; then
    run r_ra_gate 3600 M9P=$P9 RA_CUBINS=bonsai_kernels OUT=$RES/gpu1/r_ra_gate/out -- bash bonsai/run_ra_gate.sh
  else skip r_ra_gate "PTQ1_0 repack missing"; fi
  if need 30 $Q9; then
    run s_scale 3600 MODEL=$Q9 -- bash bonsai/run_scale.sh
    collect scale_runs
    run u_shatt 4800 MODEL=$Q9 OUT=$RES/gpu1/u_shatt/out -- bash bonsai/run_shatt.sh
  else for e in s_scale u_shatt; do skip $e "9B download failed"; done; fi
  if need 10 $Q9 $MTPF; then
    run t_q2bench 1800 -- bash -c 'cd bonsai && ./q2_bench "$0" bonsai_kernels.cubin' $Q9
    run t_autotune 7800 QUICK=0 MODEL=$Q9 MTP=$MTPF BONSAI_PROFILE_DIR=$TREE/bonsai/autotune_runs/profiles \
      EXTRA="--max-ctx 131072 --fill 32768 --paged-configs 16:32768,16:16384,8:65536 --agent-counts 1,2,4,8,16" -- bash bonsai/run_autotune.sh
    collect autotune_runs
  else for e in t_q2bench t_autotune; do skip $e "9B / MTP download failed"; done; fi
}
# ---- v11: one GPU-0 lane, then G0 on both T4s (one Kaggle session; G0's optional parts fit the time left)
#   v_shatt_vw   shared-tile attention: kernel arms A/B/C bit for bit, 64K 4/8/16 agents SHATT+VW / SHATT / off in one
#                session, 16K VW on/off (run_shatt_vw.sh; results also go to the paper thread)
#   v_widesplit  agent-mode splits at widths 2/3/4/8/16 classified exact / near-tie / genuine from real trajectories
#   v_cksplit    the char-51 split of agents vs plain (checkpoint pass boundary on the 1060) classified the same way
#   g_g0         experiments/distil-q4/g0/g0_entry.sh (Qwen4 vs Bonsai headroom, 2-bit teacher fidelity; its own
#                downloads and llama.cpp builds; REPORT.md in /kaggle/working/g0)
lane1_v11() { echo "v11: GPU 1 joins G0 after the GPU 0 lane"; }
lane0_v11() {
  if need 60 $Q9; then
    run v_shatt_vw 5400 MODEL=$Q9 OUT=$RES/gpu0/v_shatt_vw/out -- bash bonsai/run_shatt_vw.sh
    run v_widesplit 2400 -- bash -c 'cd bonsai && python3 wide_split_probe.py --model "$0" --widths 2,3,4,8,16 --gen 256' $Q9
    run v_cksplit 1800 -- bash -c 'cd bonsai && python3 ck_split_probe.py --model "$0"' $Q9
  else for e in v_shatt_vw v_widesplit v_cksplit; do skip $e "9B download failed"; done; fi
}
g0_v11() {   # after both lanes: G0 gets both GPUs and the time left in Kaggle's 12 h (minus 30 min for our report)
  [ -f distil-q4/g0/g0_entry.sh ] || { skip g_g0 "distil-q4/g0 not shipped"; return; }
  rm -f $Q9 $MTPF   # disk for G0's models
  local used=$(( ($(date +%s) - START) / 60 )); local b=$(( 660 - used ))
  stamp "G0 starts with BUDGET_MIN=$b"
  [ $b -gt 240 ] || { skip g_g0 "only $b min left"; return; }
  ( export LANE=gpu01 TREE=$ROOT CUDA_VISIBLE_DEVICES=0,1; unset NVP_GPU; . "$ROOT/kaggle/v5/exp.sh"
    run g_g0 $(( (b + 20) * 60 )) BUDGET_MIN=$b -- bash distil-q4/g0/g0_entry.sh )
}
# ================= run the plan's two lanes =================
declare -F lane1_$PLAN >/dev/null || { echo "FATAL: unknown PLAN $PLAN"; exit 1; }
[ "$PLAN" = v8 ] && v8_setup
# both GPUs every 10 s for the whole run: clocks, throttle reasons, utilisation, memory and the compute
# processes on each, so a slow row can be checked against contention or throttling (v9 had no record)
if [ -z "$DRY" ]; then
  ( while [ ! -e $W/bundle.done ]; do
      nvidia-smi --query-gpu=timestamp,index,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null
      nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/apps: /'
      sleep 10; done ) > $RES/gpu_monitor.csv 2>&1 &
fi
( export LANE=gpu1 TREE=$L1 CUDA_VISIBLE_DEVICES=1 NVP_GPU=1; . "$ROOT/kaggle/v5/exp.sh"; lane1_$PLAN; echo done > $W/lane1.done ) > "$RES/lane1.log" 2>&1 &
LANE1=$!
export LANE=gpu0 TREE=$ROOT CUDA_VISIBLE_DEVICES=0 NVP_GPU=0
. kaggle/v5/exp.sh
lane0_$PLAN
stamp "GPU 0 lane done; waiting for the GPU 1 lane"
wait $LANE1
[ "$PLAN" = v11 ] && g0_v11
touch $W/bundle.done
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,power.draw,clocks_throttle_reasons.active --format=csv,noheader 2>/dev/null
cat $RES/downloads.log 2>/dev/null | grep -E '^got|no file|attempt'
kaggle/v5/manifest.sh "$RES/manifest.json" "$ROOT" "$M:$W"
echo; echo "================ GPU 1 lane log ================"; cat "$RES/lane1.log"
echo; python3 kaggle/v5/report.py "$RES"
stamp "bundle v5 done"
