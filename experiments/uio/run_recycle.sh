#!/bin/bash
# Repro for run_uio3's 16-agent failure (C follow arm: prompts 12-15 genuine, splits at tokens 0/5/0/9, D exact):
# do agents admitted after others finish (recycled K/V blocks, DeltaNet / conv slots) diverge from solo?
#   1  W7: 16 agents, private ~6K-token documents (no sharing), arms B independent / C follow / D spf: every arm
#      prefills ~100K tokens, more than the pool, so every arm recycles. Exact vs solo per agent.
#   2  W1 16 agents (shared 6K document), arm C only, again: same failure, same agents (deterministic)?
# ~45-60 min. Out: ~/uio-runs/recycle-<UTC>/run.log (engine [agents] lines kept)
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$HERE/../llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=~/uio-runs/recycle-$(date -u +%Y%m%dT%H%MZ); mkdir -p "$OUT"
echo "== run_recycle.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
. "$B/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || exit 14
FAILS=0
PARTS=${PARTS:-"1 2"}
has() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
if has 1; then
echo "== 1. W7 private long documents, 16 agents, arms B C D"
timeout 4000 python3 "$B/spf_bench.py" --model "$MODEL" --agents 16 --ctx 8192 --gen 64 --doc 6000 --parts W7 --arms "B C D" --refs "$OUT/refs.json" --englog "$OUT/eng_w7.txt" > "$OUT/w7.log" 2>&1 || FAILS=$((FAILS+1))
fi
if has 2; then
echo "== 2. W1 16 agents, arms ${ARMS2:-C}"
timeout 3000 python3 "$B/spf_bench.py" --model "$MODEL" --agents 16 --ctx 8192 --gen 64 --doc 6000 --parts W1 --arms "${ARMS2:-C}" --refs "$OUT/refs.json" --englog "$OUT/eng_w1c.txt" > "$OUT/w1c.log" 2>&1 || FAILS=$((FAILS+1))
fi
for f in w7 w1c; do echo "-- $f"; grep -E "CHECK|^\s+W[17] |pool|ADMISSION|paged K/V|RESULT|Traceback|exact" "$OUT/$f.log" | head -60; done
cat "$OUT"/w7.log "$OUT"/w1c.log > "$OUT/run.log"
echo "RECYCLE DONE FAILS=$FAILS"
for f in eng_w7 eng_w1c; do echo "-- $f: engine lines (admission / follows / waits), first and last 40"; head -40 "$OUT/$f.txt" 2>/dev/null; echo "   ..."; tail -40 "$OUT/$f.txt" 2>/dev/null; done
