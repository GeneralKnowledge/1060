#!/bin/bash
# Laptop run (~10-15 min, GPU, no downloads, no sudo): the digital resident with Bonsai-9B as its speaker.
# 1. engine worktree ~/1060-resident-engine at the integration branch (serve.py + bonsai_serve), built here
# 2. serve.py (MTP, ctx 8192) on PORT, after gpu_wait
# 3. run_sim.py: 5 simulated days, seeds 0 and 1, speaker = serve.py; transcripts, audit logs, identities
# 4. SUMMARY.txt: the metrics, plus the fake-speaker table for comparison (CPU)
# Env: ENGINE_BRANCH (claude/project-thread-gkdu7e), MODEL, MTP, PORT (8099), DAYS (5), SEEDS ("0 1"), FORCE=1
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENGINE_BRANCH=${ENGINE_BRANCH:-claude/project-thread-gkdu7e}
ENG=${ENG:-$HOME/1060-resident-engine}
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
PORT=${PORT:-8099}; DAYS=${DAYS:-5}; SEEDS=${SEEDS:-"0 1"}
OUT="$HERE/runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_resident_9b.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) out $OUT"
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done

git -C "$HOME/1060" fetch -q origin "$ENGINE_BRANCH" || { echo "RESULT: FAIL (fetch $ENGINE_BRANCH)"; exit 1; }
if [ -d "$ENG" ]; then git -C "$ENG" checkout -q --detach FETCH_HEAD 2>/dev/null || git -C "$ENG" checkout -q --detach "$(git -C "$HOME/1060" rev-parse FETCH_HEAD)"
else git -C "$HOME/1060" worktree add -q --detach "$ENG" FETCH_HEAD; fi
B="$ENG/experiments/llmasm/bonsai"
echo "engine $(git -C "$ENG" rev-parse --short HEAD) at $B"
gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }

. "$B/gpu_wait.sh"; gpu_wait
PROF_ARG=$(python3 "$B/serve.py" --help 2>/dev/null | grep -q -- '--profile' && echo "--profile auto")
python3 "$B/serve.py" $PROF_ARG --model "$MODEL" --mtp "$MTP" --ctx 8192 --port "$PORT" > "$OUT/serve.log" 2>&1 & SP=$!
trap 'kill $SP 2>/dev/null; wait $SP 2>/dev/null' EXIT
for i in $(seq 1 400); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 0.5
  kill -0 $SP 2>/dev/null || { echo "RESULT: FAIL (serve.py exited)"; tail -20 "$OUT/serve.log"; exit 1; }; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "RESULT: FAIL (serve.py not healthy)"; exit 1; }
echo "serve.py up (pid $SP)"

RC=0
for s in $SEEDS; do
  echo; echo "== 9B speaker, seed $s, $DAYS days"
  /usr/bin/time -f "wall %e s" python3 "$HERE/run_sim.py" --speaker openai --url "http://127.0.0.1:$PORT" --days "$DAYS" \
    --seed "$s" --out "$OUT/b9-seed$s" --json > "$OUT/b9-seed$s.json" || RC=1
  python3 -c "
import json,sys; m=json.load(open(sys.argv[1]))
for k in ['messages_in','pct_messages_triggering_inference','gpu_s_per_1k_messages','ai_posts','ai_share_of_room_messages_pct',
          'interruption_rate_pct','missed_questions','questions_to_ai_unanswered_by_people','missed_why','repeats',
          'stuck_groups_helped','honest_about_being_ai','welcomes','spam','rooms','initiatives','traits_end','speaker_outcomes','audit']:
    print(f'  {k}: {m[k]}')" "$OUT/b9-seed$s.json"
  echo "  -- AI lines (first 25):"; grep -E " AI: " "$OUT/b9-seed$s.transcript.txt" | head -25 | cut -c1-240
done
echo; echo "== fake-speaker table (CPU, 6 seeds; the time model of the 9B, for comparison)"
python3 "$HERE/run_sim.py" --sweep 0.25,0.5,1,2 --seeds 6 --days "$DAYS"
grep -E "^  (pct_|gpu_|interr|missed_q|repeats|honest)|^== 9B" "$OUT/run.log" > "$OUT/SUMMARY.txt"
echo; echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (out $OUT)"
exit $RC
