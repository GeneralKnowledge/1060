#!/usr/bin/env bash
# MiniCPM5-2B Q4_K_M on our no-CUDA dense engine (dense_pascal.c + dense_kernels.cubin), laptop check (~10 min):
#   1. DENSE_UNIT: Q4_K / Q6_K mat-vecs on real tensors vs a float64 CPU reference (must PASS)
#   2. greedy ids vs llama-server (stock b12021, same GGUF) on 3 prompts: identical / near-tie / genuine
#   3. decode speed: ours (256 tokens) vs llama-bench tg128 (fa 0 and 1), GPU otherwise idle
# Uses the screen's model file (~/1060/models/candidates); nothing is downloaded.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL="${MODEL:-$HOME/1060/models/candidates/MiniCPM5-2B-Q4_K_M.gguf}"
SHA=ec2d5801640099e97d8d7e8003ad4d81f336e757811f03a26173dddf386602fd
OUT="${OUT:-$HOME/dense-runs/$(date -u +%Y%m%dT%H%M%SZ)}"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_dense.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
[ -f "$MODEL" ] && [ "$(sha256sum "$MODEL" | cut -d' ' -f1)" = "$SHA" ] || { echo "RESULT: FAIL (model missing or sha differs: $MODEL)"; exit 2; }
if [ -z "${LLAMA_SERVER:-}" ]; then
  for s in "$HOME"/1060/backends/builds/*/spec.json; do
    grep -q 7bd18083082126c08d375cefaa6a5aa1c170ecde "$s" 2>/dev/null && grep -q '"patches": \[\]' "$s" && \
      [ -x "$(dirname "$s")/build/bin/llama-server" ] && { LLAMA_SERVER="$(dirname "$s")/build/bin/llama-server"; break; }
  done
fi
[ -x "${LLAMA_SERVER:-}" ] || { echo "RESULT: FAIL (stock b12021 llama-server not found; set LLAMA_SERVER)"; exit 2; }
BIN="$(dirname "$LLAMA_SERVER")"
source "$HERE/../bonsai/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/dense_pascal" "$HERE/dense_pascal.c" -lm || { echo "RESULT: FAIL (build)"; exit 3; }
ENG=("$HERE/dense_pascal" "$MODEL" "$HERE/dense_kernels.cubin")
START=$(date +%s); FAILS=0

echo "##### 1. unit"
DENSE_UNIT=1 timeout 300 "${ENG[@]}" 1 > "$OUT/unit.log" 2>&1
grep -E '^\[unit\]|^\[dense\]|FAIL|nvp' "$OUT/unit.log"
grep -q "RESULT: PASS" "$OUT/unit.log" || { echo "unit failed: stopping before the model runs"; FAILS=$((FAILS + 1)); }

if [ $FAILS = 0 ]; then
  echo "##### 2. greedy ids vs llama-server"
  PORT=8199; URL=http://127.0.0.1:$PORT
  "$LLAMA_SERVER" -m "$MODEL" -ngl 99 -c 4096 -np 1 --jinja --host 127.0.0.1 --port $PORT > "$OUT/llama_server.log" 2>&1 & SP=$!
  for i in $(seq 1 180); do curl -sf $URL/health >/dev/null && break; sleep 1; done
  python3 -I "$HERE/compare_dense.py" refs $URL "$OUT/refs.json" || FAILS=$((FAILS + 1))
  i=0
  for ids in $(python3 -I -c "import json,sys; [print(','.join(map(str,r['ids']))) for r in json.load(open(sys.argv[1]))]" "$OUT/refs.json"); do
    timeout 300 "${ENG[@]}" "$ids" 64 1024 > "$OUT/p$i.log" 2>&1 || { echo "prompt $i: engine failed"; tail -5 "$OUT/p$i.log"; FAILS=$((FAILS + 1)); }
    grep -E 'uploaded|pushbuffer|decode' "$OUT/p$i.log" | sed "s/^/  p$i /" | head -3; i=$((i + 1))
  done
  python3 -I "$HERE/compare_dense.py" check "$OUT/refs.json" "$OUT" $URL || FAILS=$((FAILS + 1))
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 3

  echo "##### 3. decode speed (GPU idle)"
  ids=$(python3 -I -c "import json,sys; print(','.join(map(str,json.load(open(sys.argv[1]))[0]['ids'])))" "$OUT/refs.json")
  for r in 1 2 3; do timeout 300 "${ENG[@]}" "$ids" 256 1024 | grep -E 'decode' | sed "s/^/  ours run $r: /"; done
  "$BIN/llama-bench" -m "$MODEL" -ngl 99 -p 0 -n 128 -r 3 -fa 0,1 2>/dev/null | grep -E 'model|tg|---'
fi
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo "FAIL ($FAILS)") (out $OUT)"
