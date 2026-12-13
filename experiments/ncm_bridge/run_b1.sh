#!/bin/bash
# NCM bridge B1 quick (~25-35 min): 9B (our engine, default adaptive MTP) and 27B (our engine, PTQ1_0, MTP off) greedy
# answers, thinking off, max 512 new tokens, to GSM8K-50 + code-10 + the 4 table prompts (b1_gen.py, exact token ids);
# then the offline B1a ceiling simulation (b1_sim.py: 27B answers as cached lossless drafts for the 9B, B0 costs).
# Env: MODEL9, MTP9, MODEL27, MAXNEW (512), LIMIT (0 = all 64 prompts)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$HERE/../llmasm/bonsai"
MODEL9=${MODEL9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP9=${MTP9:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
MODEL27=${MODEL27:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
MAXNEW=${MAXNEW:-512}; LIMIT=${LIMIT:-0}
OUT="$HERE/b1_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
START=$(date +%s); ts() { date -u +%H:%M:%SZ; }
echo "== run_b1.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
for f in "$MODEL9" "$MTP9" "$MODEL27"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing model: '$f')"; exit 1; }; done
echo "27B model: $MODEL27"
. "$B/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
FAILS=0
echo "[$(ts)] 9B answers"
python3 "$HERE/b1_gen.py" --model "$MODEL9" --mtp "$MTP9" --label 9b --ctx 4096 --max-new $MAXNEW --limit $LIMIT \
  --out "$OUT/answers_9b.jsonl" --log "$OUT/engine_9b.log" || FAILS=$((FAILS + 1))
pkill -x bonsai_serve 2>/dev/null; sleep 3; gpu_wait >/dev/null
echo "[$(ts)] 27B answers"
python3 "$HERE/b1_gen.py" --model "$MODEL27" --label 27b --ctx 4096 --max-new $MAXNEW --limit $LIMIT \
  --out "$OUT/answers_27b.jsonl" --log "$OUT/engine_27b.log" || FAILS=$((FAILS + 1))
pkill -x bonsai_serve 2>/dev/null
echo "[$(ts)] simulation"
python3 "$HERE/b1_sim.py" --verifier "$OUT/answers_9b.jsonl" --plans "$OUT/answers_27b.jsonl" --plans-tokenizer "$MODEL9" > "$OUT/SUMMARY.md" || FAILS=$((FAILS + 1))
echo; echo "Xid lines since start:"; journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
echo; cat "$OUT/SUMMARY.md"
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; $FAILS failed steps; out $OUT"
[ $FAILS = 0 ] && echo "RESULT: PASS" || echo "RESULT: PARTIAL ($FAILS failed steps)"
