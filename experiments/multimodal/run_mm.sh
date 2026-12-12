#!/usr/bin/env bash
# Experiment B, milestone 1 on the laptop (~10-15 min, ~0.8 GB of downloads the first time):
#   0  setup: venv ~/mm-venv (kokoro-onnx, faster-whisper), models ~/mm-models, find llama-mtmd-cli
#   1  start the 9B (bonsai serve.py, MTP, ctx MM_CTX=8192) and keep it resident
#   2  test inputs: a picture with known content + 4 spoken questions made by Kokoro (another voice)
#   3  A: scripted conversation, all perception on CPU: picture, speech, history, long-term memory, Kokoro reply;
#         VRAM and RAM sampled every 0.5 s
#   4  B: the picture again with vision on the GPU *beside* the resident 9B (GPU gate: lock + free-VRAM check),
#         then the same greedy request to the 9B before and after, to show the engine is unaffected  (GPU_VISION=0 skips)
#   5  summary: SUMMARY.txt
# Env: MODEL, MTP (9B files), MM_CTX, VISION_BIN (llama-mtmd-cli), PORT, GPU_VISION.
# EXT_SERVER=1: use an LLM server already listening on PORT instead of starting the 9B (CPU self-test in the cloud).
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
BONSAI="$HERE/../llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
MM_CTX=${MM_CTX:-8192}; PORT=${PORT:-8099}; GPU_VISION=${GPU_VISION:-1}
VENV=${VENV:-$HOME/mm-venv}; MD=${MM_MODELS:-$HOME/mm-models}
OUT="$HERE/mm_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
STAGES=(); stage() { STAGES+=("$1: $2${3:+ ($3)}"); echo "STAGE $1: $2${3:+ ($3)}"; }
echo "== run_mm.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -n "$EXT_SERVER" ] && FORCE=1
. "$BONSAI/gpu_wait.sh"; gpu_wait
SPID=; MPID=
cleanup() { [ -n "$MPID" ] && kill $MPID 2>/dev/null; [ -n "$SPID" ] && { kill $SPID 2>/dev/null; wait $SPID 2>/dev/null; }; }
trap cleanup EXIT
finish() {
  { echo "run_mm.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) ctx $MM_CTX"
    printf '%s\n' "${STAGES[@]}"; echo
    [ -f "$OUT/checkA.txt" ] && { echo "== A: CPU perception, 9B resident"; cat "$OUT/checkA.txt"; echo; }
    [ -f "$OUT/mem.txt" ] && { echo "== memory during A (MiB)"; cat "$OUT/mem.txt"; echo; }
    [ -f "$OUT/kokoro9000.txt" ] && { echo "== existing Kokoro service check (port 9000)"; cat "$OUT/kokoro9000.txt"; echo; }
    [ -f "$OUT/stageB.txt" ] && { echo "== B: vision on GPU beside the 9B"; cat "$OUT/stageB.txt"; echo; }
    echo "RESULT: $1"; } > "$OUT/SUMMARY.txt"
  echo; cat "$OUT/SUMMARY.txt"; [ "$1" = PASS ] && exit 0; exit 1
}

# ---- 0 setup
[ -n "$EXT_SERVER" ] || for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { stage setup FAIL "missing $f"; finish FAIL; }; done
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV" || { stage setup FAIL "python3 -m venv (apt install python3-venv?)"; finish FAIL; }
"$VENV/bin/pip" install -q kokoro-onnx faster-whisper soundfile pillow 2>&1 | grep -v -i notice
"$VENV/bin/python" -c "import kokoro_onnx, faster_whisper, soundfile" || { stage setup FAIL "pip install"; finish FAIL; }
mkdir -p "$MD"
get() {  # url file sha256
  [ -f "$MD/$2" ] && echo "$3  $MD/$2" | sha256sum -c --quiet 2>/dev/null && return 0
  echo "downloading $2"; curl -sSLf -o "$MD/$2.part" "$1" && mv "$MD/$2.part" "$MD/$2" &&
    echo "$3  $MD/$2" | sha256sum -c --quiet
}
KR=https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0
HF=https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main
get $KR/kokoro-v1.0.int8.onnx kokoro-v1.0.int8.onnx 6e742170d309016e5891a994e1ce1559c702a2ccd0075e67ef7157974f6406cb &&
get $KR/voices-v1.0.bin voices-v1.0.bin bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d &&
get $HF/SmolVLM-500M-Instruct-Q8_0.gguf SmolVLM-500M-Instruct-Q8_0.gguf 9d4612de6a42214499e301494a3ecc2be0abdd9de44e663bda63f1152fad1bf4 &&
get $HF/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf mmproj-SmolVLM-500M-Instruct-Q8_0.gguf d1eb8b6b23979205fdf63703ed10f788131a3f812c7b1f72e0119d5d81295150 ||
  { stage setup FAIL "model download"; finish FAIL; }
if [ -z "$VISION_BIN" ]; then
  for d in $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin $HOME/llama.cpp/build/bin; do
    [ -x "$d/llama-mtmd-cli" ] && { VISION_BIN="$d/llama-mtmd-cli"; break; }; done
fi
if [ -z "$VISION_BIN" ]; then   # CPU+CUDA build of current llama.cpp, only the one tool (~10 min, once)
  echo "no llama-mtmd-cli found: building one in ~/mm-llama.cpp"
  [ -d $HOME/mm-llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp $HOME/mm-llama.cpp
  CUDA_ARGS=; [ -x /usr/lib/nvidia-cuda-toolkit/bin/nvcc ] && CUDA_ARGS="-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61 -DCMAKE_CUDA_COMPILER=/usr/lib/nvidia-cuda-toolkit/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=g++-12"
  (cd $HOME/mm-llama.cpp && cmake -B build -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release $CUDA_ARGS > build.log 2>&1 &&
   cmake --build build -j4 --target llama-mtmd-cli >> build.log 2>&1) && VISION_BIN=$HOME/mm-llama.cpp/build/bin/llama-mtmd-cli
fi
[ -x "$VISION_BIN" ] || { stage setup FAIL "no llama-mtmd-cli"; finish FAIL; }
VDIR=$(dirname "$VISION_BIN"); VCUDA=0
{ ls "$VDIR"/libggml-cuda* >/dev/null 2>&1 || ldd "$VISION_BIN" 2>/dev/null | grep -q cuda; } && VCUDA=1
VCUDA=${VCUDA_OVERRIDE:-$VCUDA}   # tests only
stage setup PASS "vision $VISION_BIN, cuda=$VCUDA"
export MM_VISION_BIN="$VISION_BIN" MM_VISION_MODEL="$MD/SmolVLM-500M-Instruct-Q8_0.gguf" \
  MM_VISION_MMPROJ="$MD/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf" MM_KOKORO_MODEL="$MD/kokoro-v1.0.int8.onnx" \
  MM_KOKORO_VOICES="$MD/voices-v1.0.bin" MM_WHISPER_DIR="$MD/whisper" MM_SERVER="http://127.0.0.1:$PORT" MM_HERE="$HERE"
PY="$VENV/bin/python -I"
# an existing Kokoro service (an older note says port 9000)? read-only look, reported in the summary
{ echo "listening on 9000: $(ss -ltnp 2>/dev/null | grep -E ':9000\b' | sed 's/  */ /g' || true)"
  for u in / /health /docs /openapi.json /v1/models /v1/audio/voices; do
    c=$(curl -s -m 3 -o "$OUT/k9000.body" -w '%{http_code}' "http://127.0.0.1:9000$u" 2>/dev/null)
    echo "GET :9000$u -> ${c:-none} $(head -c 160 "$OUT/k9000.body" 2>/dev/null | tr '\n' ' ')"; done; } > "$OUT/kokoro9000.txt" 2>&1

# ---- 1 the 9B, resident for the whole run
vram() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || echo 0; }
echo "VRAM before 9B: $(vram) MiB"
if [ -z "$EXT_SERVER" ]; then
gcc -O2 -Wall -Wno-unused-function -o "$BONSAI/bonsai_serve" "$BONSAI/bonsai_serve.c" -lm || { stage engine FAIL "gcc"; finish FAIL; }
python3 "$BONSAI/serve.py" --model "$MODEL" --mtp "$MTP" --ctx "$MM_CTX" --port "$PORT" > "$OUT/serve.log" 2>&1 & SPID=$!
fi
T0=$(date +%s.%N); ok=0
for i in $(seq 1 600); do
  curl -sf -m 300 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Say OK."}],"max_tokens":4}' > /dev/null && { ok=1; break; }
  [ -z "$SPID" ] || kill -0 $SPID 2>/dev/null || break; sleep 1
done
[ $ok = 1 ] || { tail -20 "$OUT/serve.log"; stage engine FAIL "9B did not answer"; finish FAIL; }
VR9=$(vram)
stage engine PASS "LLM up in $(python3 -c "import sys,time; print(round(time.time()-float(sys.argv[1]),1))" $T0) s, VRAM used $VR9 MiB at ctx $MM_CTX"

# ---- 2 test inputs
$PY "$HERE/make_fixtures.py" "$OUT/fx" --kokoro-model "$MM_KOKORO_MODEL" --kokoro-voices "$MM_KOKORO_VOICES" ||
  { stage fixtures FAIL; finish FAIL; }

# ---- 3 A: scripted conversation, perception on CPU
( peak_v=0; peak_r=0; while :; do
    v=$(vram); r=$(free -m | awk '/Mem:/{print $3}')
    [ "${v:-0}" -gt $peak_v ] && peak_v=$v; [ "$r" -gt $peak_r ] && peak_r=$r
    echo "VRAM used peak $peak_v MiB (9B alone $VR9); RAM used peak $peak_r of $(free -m | awk '/Mem:/{print $2}') MiB, swap used $(free -m | awk '/Swap:/{print $3}') MiB" > "$OUT/mem.txt"
    sleep 0.5; done ) & MPID=$!
MM_STATE="$OUT/stateA" MM_VISION_DEVICE=cpu MM_WARM=0 $PY "$HERE/assistant.py" script "$OUT/fx/turns.json" --outdir "$OUT/A" --fresh \
  > "$OUT/A.jsonl" 2> "$OUT/A.err"; rc=$?
kill $MPID 2>/dev/null; MPID=
[ $rc = 0 ] || tail -20 "$OUT/A.err"
$PY "$HERE/check_run.py" "$OUT/A.jsonl" "$OUT/stateA/memory.json" > "$OUT/checkA.txt"; crc=$?
cat "$OUT/checkA.txt"
if [ $rc != 0 ]; then stage A FAIL "assistant exit $rc"; elif [ $crc != 0 ]; then stage A FAIL "checks"; else stage A PASS; fi

# ---- 4 B: vision on the GPU beside the 9B
if [ "$GPU_VISION" = 1 ] && [ $VCUDA = 1 ]; then
  probe() { python3 "$HERE/probe9b.py" "http://127.0.0.1:$PORT" 2>>"$OUT/probe.err"; }
  before=$(probe); vr_before=$(vram)
  ( peak=0; while :; do v=$(vram)
      [ "${v:-0}" -gt $peak ] && peak=$v; echo $peak > "$OUT/vpeakB"; sleep 0.2; done ) & MPID=$!
  $PY - "$OUT" > "$OUT/B.json" 2> "$OUT/B.err" <<'EOF'
import json, sys, os
sys.path.insert(0, os.environ.get("MM_HERE", "."))
from perception import Vision
out = sys.argv[1]
res = {}
for dev in ("gpu", "cpu", "gpu"):
    v = Vision(os.environ["MM_VISION_BIN"], os.environ["MM_VISION_MODEL"], os.environ["MM_VISION_MMPROJ"], device=dev)
    text, tm = v.describe(os.path.join(out, "fx", "scene.png"))
    res.setdefault(dev, []).append({"text": text, **tm})
print(json.dumps(res, indent=1))
EOF
  brc=$?; kill $MPID 2>/dev/null; MPID=
  after=$(probe); vr_after=$(vram); alive=0; { [ -z "$SPID" ] || kill -0 $SPID 2>/dev/null; } && alive=1
  { echo "vision runs (device, seconds, used):"
    python3 -c 'import json,sys
d=json.load(open(sys.argv[1]))
for dev,runs in d.items():
    for r in runs: print("  asked %s: %s s on %s: %s" % (dev, r["vision_s"], r["vision_device"], r["text"][:160]))' "$OUT/B.json" 2>&1 || tail -5 "$OUT/B.err"
    echo "VRAM peak during B: $(cat "$OUT/vpeakB" 2>/dev/null) MiB (9B alone $VR9)"
    echo "9B before: $before"; echo "9B after:  $after"
    echo "VRAM used with only the 9B: before $vr_before MiB, after $vr_after MiB"
    same=$(python3 -c 'import json,sys
try:
    b, a = json.loads(sys.argv[1]), json.loads(sys.argv[2])
except Exception:
    print("NO"); sys.exit()
ok = b["hash"] == a["hash"] and len(b["hash"]) == 1
slow = (b["tok_s_median"] - a["tok_s_median"]) / b["tok_s_median"]
print(("yes" if ok else "NO") + f" speed change {-slow:+.1%}" + (" SLOWER" if slow > 0.05 else ""))' "$before" "$after")
    echo "engine alive after B: $alive; same greedy text (3 runs each): $same"
    dmesg 2>/dev/null | grep -i xid | tail -3; } > "$OUT/stageB.txt"
  cat "$OUT/stageB.txt"
  ongpu=$(grep -c '"vision_device": "gpu"' "$OUT/B.json" 2>/dev/null); echo "vision runs that actually used the GPU: ${ongpu:-0} of 2" >> "$OUT/stageB.txt"
  if [ "${ongpu:-0}" = 0 ]; then stage B FAIL "vision never got the GPU (see stageB.txt)"
  elif [ $brc = 0 ] && [ $alive = 1 ] && case "$same" in yes*) ! echo "$same" | grep -q SLOWER;; *) false;; esac && [ $((vr_after - vr_before)) -le 16 ]; then stage B PASS; else stage B FAIL "see stageB.txt"; fi
else
  stage B SKIP "GPU_VISION=$GPU_VISION, cuda build=$VCUDA"
fi

bad=0; for s in "${STAGES[@]}"; do case "$s" in *FAIL*) bad=1;; esac; done
finish $([ $bad = 0 ] && echo PASS || echo FAIL)
