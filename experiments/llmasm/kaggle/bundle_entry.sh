#!/bin/bash
# One substantial Kaggle run (queue waits are long, so checks are batched, never run one by one):
#   part 1  Qwen3-0.6B Q8_0: qwen3_entry.sh (unit tests, speed vs llama.cpp, greedy ids vs llama.cpp,
#           teacher-forced fp32 check); it also builds llama.cpp, which part 2 reuses
#   part 2  Bonsai-9B Q2_0 (Qwen3.5 hybrid, ternary): ../bonsai/bench_bonsai.sh unchanged, our engine vs
#           llama-server on the same T4, same GGUF, same prompt ids, greedy ids compared near-tie aware
#   part 3  Bonsai-9B MTP speculative decoding: ../bonsai/run_mtp.sh unchanged (needs the PQ2_0-MTP GGUF)
# llama.cpp and our engine both use GPU 0 only (Kaggle gives two T4s; llama.cpp would split layers).
LOG=/kaggle/working/bundle.log; [ -d /kaggle/working ] || LOG=bundle.log
exec > >(tee "$LOG") 2>&1
export CUDA_VISIBLE_DEVICES=0 FORCE=1
W=/tmp/k3; mkdir -p $W/models
START=$(date +%s)
stamp() { echo "[$(( $(date +%s) - START )) s] $*"; }
# Bonsai downloads run in the background while part 1 works. File names come from the HF API.
hf_get() {   # hf_get <author> <model-name substring> <file regex> <out>
  python3 - "$@" <<'PY'
import json, re, sys, urllib.request, shutil, time
author, sub, rx, out = sys.argv[1:]
q = urllib.request.urlopen(f"https://huggingface.co/api/models?author={author}&search={sub}&limit=100", timeout=60)
for m in json.load(q):
    info = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{m['id']}", timeout=60))
    for s in info.get("siblings", []):
        if re.fullmatch(rx, s["rfilename"]):
            url = f"https://huggingface.co/{m['id']}/resolve/main/{s['rfilename']}"
            print("downloading", url, flush=True); t = time.time()
            with urllib.request.urlopen(url, timeout=600) as r, open(out, "wb") as f: shutil.copyfileobj(r, f, 1 << 24)
            print(f"got {out}: {__import__('os').path.getsize(out) / 1e9:.2f} GB in {time.time() - t:.0f} s"); sys.exit(0)
print(f"no file matching {rx} in {author}/*{sub}*"); sys.exit(1)
PY
}
Q2=$W/models/Ternary-Bonsai-2-9B-Q2_0.gguf; MTPF=$W/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf
( hf_get prism-ml Ternary-Bonsai-2-9B 'Ternary-Bonsai-2-9B-Q2_0\.gguf' $Q2 > $W/dl_q2.log 2>&1
  hf_get prism-ml Ternary-Bonsai-2-9B '(.*/)?Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0\.gguf' $MTPF > $W/dl_mtp.log 2>&1 ) &
DL=$!
# Bonsai engine: the 1060 source with nvt.h (Turing) in place of nvp.h, sm_75 kernels
sed -i 's#"../pascal/nvp.h"#"nvt.h"#; s#"../pascal/gguf_min.h"#"gguf_min.h"#' bonsai_pascal.c
cp bonsai_kernels_sm75.cubin bonsai_kernels.cubin
stamp "== PART 1: Qwen3-0.6B"
bash qwen3_entry.sh; P1=$?
stamp "part 1 exit $P1"
stamp "== waiting for the Bonsai downloads"
wait $DL; cat $W/dl_q2.log $W/dl_mtp.log
export LLAMA_BIN=$W/llama.cpp/build/bin
P2=1; P3=skipped
grep -m1 '^llama.cpp ' $W/llama_build.log
if [ -s $Q2 ] && [ -x $LLAMA_BIN/llama-server ]; then
  stamp "== PART 2: Bonsai-9B Q2_0, our engine vs llama.cpp"
  MODEL=$Q2 ROUNDS=2 RUNS=3 NGEN=128 bash bench_bonsai.sh; P2=$?
elif [ -s $Q2 ]; then
  # no llama.cpp: still measure our engine (speed, repeatability) so the run is not wasted
  stamp "== PART 2 (no llama.cpp build): Bonsai-9B Q2_0, our engine only"
  gcc -O2 -Wall -Wno-unused-function -o bonsai_pascal bonsai_pascal.c -lm && \
  BONSAI_REPEAT=4 timeout 900 ./bonsai_pascal $Q2 bonsai_kernels.cubin 760,6511,314,9338,369 128 1024 2>&1 | tr '\r' '\n' > bonsai_only.log
  P2=$?; grep -E 'uploaded in|decode|runs, token|FAIL|generated' bonsai_only.log
  grep -q 'token ids identical in every run' bonsai_only.log || P2=1
  [ $P2 = 0 ] && P2="ours-only"
else
  echo "part 2 skipped: Bonsai download failed"
fi
stamp "part 2: $P2"
if [ -s $Q2 ] && [ -s $MTPF ] && [ "$P2" != 1 ]; then
  stamp "== PART 3: Bonsai-9B MTP speculative decoding"
  [ -x $LLAMA_BIN/llama-server ] || export SKIP_LLAMA=1
  MODEL=$Q2 MTP=$MTPF CONFIGS="1:0 2:0 2:32768" RUNS=3 bash run_mtp.sh; P3=$?
  stamp "part 3 exit $P3"
fi
nvidia-smi --query-gpu=index,clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader
echo "== BUNDLE SUMMARY: part 1 (Qwen3) exit $P1, part 2 (Bonsai-9B vs llama.cpp) exit $P2, part 3 (MTP) $P3"
grep -hE 'speed-up|no-CUDA engine :|llama.cpp CUDA :|K3 OK|K3:|BENCH|MTP ND=.*median|MTP OK|MTP FAILED|first difference|identical|near-tie' "$LOG" | grep -v '^\[' | tail -40
[ $P1 = 0 ] && [ "$P2" = 0 ] && { [ $P3 = skipped ] || [ $P3 = 0 ]; }
