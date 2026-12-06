#!/bin/bash
# One substantial Kaggle run (the GPU queue can take hours, so everything is batched). Runs from the packed
# experiments/llmasm tree; kaggle/nvt.h (Turing) replaces pascal/nvp.h and the sm_75 cubins replace the sm_61
# ones, so every 1060 script runs unchanged. Parts, safest first (a GPU hang late on cannot cost the early ones):
#   1 Qwen3-0.6B: greedy ids + speed vs llama.cpp (fp32 check already passed: SKIP_REF)
#   2 Bonsai-9B Q2_0 vs llama.cpp (bench_bonsai.sh)         3 Bonsai-9B MTP (run_mtp.sh)
#   4 server mode (run_serve.sh, AGENT=0)                    5 T4 tuning sweep (kaggle/t4_tune.sh)
#   6 Bonsai-27B Q2_0: per-layer check vs fp32 NumPy (run_27b.sh CHECK=1), then vs llama.cpp (bench_bonsai.sh)
# llama.cpp and our engine use GPU 0 only. PARTS="1 2 ..." selects parts.
ROOT=$(cd "$(dirname "$0")/.." && pwd); cd "$ROOT"
LOGDIR=/kaggle/working; [ -d $LOGDIR ] || LOGDIR=$ROOT/out; mkdir -p $LOGDIR
exec > >(tee "$LOGDIR/bundle.log") 2>&1
export CUDA_VISIBLE_DEVICES=0 FORCE=1 OMP_NUM_THREADS=4
PARTS=${PARTS:-"1 2 3 4 5 6"}
W=/tmp/k3; M=$W/models; mkdir -p $M
START=$(date +%s)
stamp() { echo "[$(( $(date +%s) - START )) s] $*"; }
want() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv,noheader; df -h /tmp | tail -1; free -g | head -2; nproc
# --- Turing in place of Pascal
cp kaggle/nvt.h pascal/nvp.h
cp kaggle/qwen3_kernels_sm75.cubin pascal/qwen3_kernels.cubin; cp kaggle/test_kernels_sm75.cubin pascal/test_kernels.cubin
cp kaggle/bonsai_kernels_sm75.cubin bonsai/bonsai_kernels.cubin
gcc -O2 -Wall -Wno-unused-function -o bonsai/bonsai_pascal bonsai/bonsai_pascal.c -lm || { echo "FAIL build bonsai_pascal"; exit 1; }
# --- downloads in the background (file names from the Hugging Face API)
hf_get() {   # hf_get <author> <model-name substring> <file regex> <out>
  [ -s "$4" ] && return 0
  python3 - "$@" <<'PY'
import json, os, re, shutil, sys, time, urllib.request
author, sub, rx, out = sys.argv[1:]
for m in json.load(urllib.request.urlopen(f"https://huggingface.co/api/models?author={author}&search={sub}&limit=100", timeout=60)):
    info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{m['id']}", timeout=60))
    for s in info.get("siblings", []):
        if re.fullmatch(rx, s["rfilename"]):
            url = f"https://huggingface.co/{m['id']}/resolve/main/{s['rfilename']}"
            print("downloading", url, flush=True); t = time.time()
            with urllib.request.urlopen(url, timeout=600) as r, open(out + ".part", "wb") as f: shutil.copyfileobj(r, f, 1 << 24)
            os.rename(out + ".part", out)
            print(f"got {out}: {os.path.getsize(out) / 1e9:.2f} GB in {time.time() - t:.0f} s"); sys.exit(0)
print(f"no file matching {rx} in {author}/*{sub}*"); sys.exit(1)
PY
}
Q9=$M/Ternary-Bonsai-2-9B-Q2_0.gguf; MTPF=$M/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf; Q27=$M/Ternary-Bonsai-2-27B-Q2_0.gguf
( hf_get prism-ml Ternary-Bonsai-2-9B 'Ternary-Bonsai-2-9B-Q2_0\.gguf' $Q9
  hf_get prism-ml Ternary-Bonsai-2-9B '(.*/)?Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0\.gguf' $MTPF
  want 6 && hf_get prism-ml Ternary-Bonsai-2-27B '(.*/)?Ternary-Bonsai-2-27B-Q2_0\.gguf' $Q27 ) > $W/downloads.log 2>&1 &
DL=$!
# --- part 1 (also builds llama.cpp b12021 for sm_75, which every later part uses)
( cd kaggle && cp ../pascal/{gguf_min.h,qwen3_pascal.c,detok.py,ref_generate.py,check_ref.py} ../bonsai/compare_ids.py . \
  && cp qwen3_kernels_sm75.cubin qwen3_kernels.cubin && cp test_kernels_sm75.cubin test_kernels.cubin )
stamp "== PART 1: Qwen3-0.6B (+ llama.cpp build)"
( cd kaggle && SKIP_REF=1 bash qwen3_entry.sh ); R1=$?
stamp "part 1 exit $R1"
export LLAMA_BIN=$W/llama.cpp/build/bin
grep -m1 '^llama.cpp ' $W/llama_build.log
[ -x $LLAMA_BIN/llama-server ] || { echo "llama.cpp missing: later parts run our engine only"; export SKIP_LLAMA=1; }
wait $DL; cat $W/downloads.log
R2=-; R3=-; R4=-; R5=-; R6a=-; R6b=-
if want 2 && [ -s $Q9 ]; then
  stamp "== PART 2: Bonsai-9B Q2_0 vs llama.cpp"
  if [ -z "$SKIP_LLAMA" ]; then MODEL=$Q9 ROUNDS=2 RUNS=3 timeout 1800 bash bonsai/bench_bonsai.sh; R2=$?
  else BONSAI_REPEAT=4 timeout 900 bonsai/bonsai_pascal $Q9 bonsai/bonsai_kernels.cubin 760,6511,314,9338,369 128 1024 | tr '\r' '\n' | grep -E 'uploaded in|decode|runs, token|FAIL'; R2=$?; fi
  stamp "part 2 exit $R2"
fi
if want 3 && [ -s $Q9 ] && [ -s $MTPF ]; then
  stamp "== PART 3: Bonsai-9B MTP"
  MODEL=$Q9 MTP=$MTPF CONFIGS="1:0 2:0 2:32768" RUNS=3 timeout 1800 bash bonsai/run_mtp.sh; R3=$?
  stamp "part 3 exit $R3"
fi
if want 4 && [ -s $Q9 ] && [ -s $MTPF ]; then
  stamp "== PART 4: server mode (run_serve.sh, no agent harness)"
  MODEL=$Q9 MTP=$MTPF AGENT=0 timeout 3600 bash bonsai/run_serve.sh; R4=$?
  cp -r bonsai/serve_runs $LOGDIR/ 2>/dev/null
  stamp "part 4 exit $R4"
fi
if want 5 && [ -s $Q9 ]; then
  stamp "== PART 5: T4 tuning sweep"
  MODEL=$Q9 OUT=$LOGDIR/t4_tune timeout 3600 bash kaggle/t4_tune.sh; R5=$?
  stamp "part 5 exit $R5"
fi
if want 6 && [ -s $Q27 ]; then
  stamp "== PART 6a: Bonsai-27B Q2_0, token 0 per layer vs the fp32 NumPy reference"
  MODEL=$Q27 CHECK=1 timeout 3600 bash bonsai/run_27b.sh; R6a=$?
  stamp "part 6a exit $R6a"
  stamp "== PART 6b: Bonsai-27B Q2_0 vs llama.cpp"
  if [ -z "$SKIP_LLAMA" ]; then MODEL=$Q27 ROUNDS=1 RUNS=3 timeout 2400 bash bonsai/bench_bonsai.sh; R6b=$?
  else BONSAI_REPEAT=4 timeout 1200 bonsai/bonsai_pascal $Q27 bonsai/bonsai_kernels.cubin 760,6511,314,9338,369 128 1024 | tr '\r' '\n' | grep -E 'uploaded in|decode|runs, token|FAIL'; R6b=$?; fi
  stamp "part 6b exit $R6b"
elif want 6; then echo "part 6 skipped: 27B download failed"; R6a=1; fi
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
echo
echo "== BUNDLE SUMMARY (exit codes; - = not run): qwen3 $R1 | 9B $R2 | MTP $R3 | server $R4 | tuning $R5 | 27B layers $R6a | 27B bench $R6b"
grep -aE '^(no-CUDA engine :|llama.cpp CUDA :|speed-up)|BENCH (OK|FAILED)|MTP ND=.*(median|vs llama)|MTP (OK|FAILED)|K3 OK|K3:|RESULT|^(PASS|FAIL) |^dec_|^pre_|worst layer|LAYERS OK|LAYER CHECK FAILED|first diff|near-tie' "$LOGDIR/bundle.log" | grep -v '^\[' | tail -80
for r in $R1 $R2 $R3 $R4 $R5 $R6a $R6b; do [ "$r" = - ] || [ "$r" = 0 ] || exit 1; done
exit 0
