#!/usr/bin/env bash
# ixOS phone MTP, step 1 on the laptop (~30 min, CPU only, GPU untouched):
#  1. which Bonsai-2 MTP files PrismML publishes (4B? 9B),
#  2. graft the 9B MTP layer (Q8_0) onto the Q2_0 trunk -> one GGUF stock llama.cpp can load,
#  3. build stock llama.cpp b12596 (the version ixOS ships on the iPhone), CPU only,
#  4. greedy plain vs MTP (1 and 2 drafts): same text? acceptance? (CPU tok/s says little about Metal).
# Output: runs/<UTC time>/SUMMARY.txt
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
MODELS=${MODELS:-$HOME/1060/models}
TRUNK=${TRUNK:-$MODELS/Ternary-Bonsai-2-9B-Q2_0.gguf}
PRISM=${PRISM:-$MODELS/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
OUTM=${OUTM:-$MODELS/Ternary-Bonsai-2-9B-Q2_0-MTP.gguf}
LLAMA=${LLAMA:-$HOME/llama-b12596}
TAG=${TAG:-b12596}
PORT=${PORT:-8188}
THREADS=${THREADS:-6}
OUT="$HERE/runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
S="$OUT/SUMMARY.txt"; say() { echo "$*" | tee -a "$S"; }
queue() { if command -v forge >/dev/null 2>&1; then forge queue run --note "1060 ixos-mtp" -- "$@"; else "$@"; fi; }

say "== ixos-mtp step 1 ($(date -u +%FT%TZ), $(git -C "$HERE" rev-parse --short HEAD))"

say "-- 1. PrismML MTP files on Hugging Face"
for repo in Ternary-Bonsai-2-4B-gguf Ternary-Bonsai-2-9B-gguf; do
  curl -sf "https://huggingface.co/api/models/prism-ml/$repo/tree/main" -o "$OUT/$repo.json" \
    && python3 -c "import json,sys; fs=json.load(open(sys.argv[1])); print(sys.argv[2]+':', ', '.join(f\"{f['path']} ({f.get('size',0)/1e9:.2f} GB)\" for f in fs if f['path'].endswith('.gguf')))" "$OUT/$repo.json" "$repo" | tee -a "$S" \
    || say "$repo: listing failed"
done
ls -la "$MODELS" | grep -i "bonsai-2" | tee -a "$S"

say "-- 2. graft"
if [ -s "$OUTM" ]; then say "exists: $OUTM"; else
  python3 -I "$HERE/graft_mtp.py" "$TRUNK" "$PRISM" "$OUTM" 2>&1 | tee -a "$S"
fi
[ -s "$OUTM" ] || { say "RESULT FAIL: no grafted file"; exit 1; }
say "sha256 $(sha256sum "$OUTM" | cut -c1-64)  size $(stat -c %s "$OUTM")"

say "-- 3. stock llama.cpp $TAG (CPU)"
if [ ! -x "$LLAMA/build/bin/llama-server" ]; then
  [ -d "$LLAMA/.git" ] || git clone -q --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$LLAMA" || { say "RESULT FAIL: clone"; exit 1; }
  (cd "$LLAMA" && cmake -S . -B build -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release > "$OUT/cmake.log" 2>&1 \
    && queue cmake --build build --target llama-server -j4 > "$OUT/build.log" 2>&1) || { say "RESULT FAIL: build (tail):"; tail -20 "$OUT/build.log" | tee -a "$S"; exit 1; }
fi
say "llama-server: $("$LLAMA/build/bin/llama-server" --version 2>&1 | head -2 | tr '\n' ' ')"

say "-- 4. greedy plain vs MTP (CPU, $THREADS threads)"
run() {  # label, extra args
  local label=$1; shift
  "$LLAMA/build/bin/llama-server" -m "$OUTM" -c 4096 -t "$THREADS" -ngl 0 --metrics --host 127.0.0.1 --port $PORT "$@" > "$OUT/server_$label.log" 2>&1 & local P=$!
  for i in $(seq 1 300); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 2; done
  if curl -sf http://127.0.0.1:$PORT/health >/dev/null; then
    python3 -I "$HERE/mtp_check.py" --url http://127.0.0.1:$PORT --label "$label" --out "$OUT/results.jsonl" 2>&1 | tee -a "$OUT/check.log"
  else say "$label: server did not start:"; tail -15 "$OUT/server_$label.log" | tee -a "$S"; fi
  kill $P 2>/dev/null; wait $P 2>/dev/null
  grep -i -m3 "mtp\|nextn\|speculative" "$OUT/server_$label.log" | sed "s/^/  [$label log] /" | tee -a "$S"
}
run plain
run mtp1 --spec-type draft-mtp --spec-draft-n-max 1
run mtp2 --spec-type draft-mtp --spec-draft-n-max 2
[ -s "$OUT/results.jsonl" ] && python3 -I "$HERE/compare.py" "$OUT/results.jsonl" | tee -a "$S"
if grep -q "SUMMARY mtp1" "$S" && ! grep -q " NO$" "$S"; then say "RESULT PASS"; else say "RESULT CHECK (see above)"; fi
