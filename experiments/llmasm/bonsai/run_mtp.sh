#!/bin/bash
# MTP speculative decoding in the no-CUDA engine: the trunk verifies 1 + ND tokens per pass (one weight
# read), the Q8_0 MTP layer of the PQ2_0-MTP GGUF drafts the next ones. Checks: generated ids vs the
# one-token engine and vs llama.cpp greedy (near-tie aware), tok/s, acceptance. ~6 min. No sudo, no downloads.
#   CONFIGS="ND:DRAFT_VOCAB ..." settings to try (DRAFT_VOCAB 0 = full head); NGEN tokens; RUNS timed runs after a warm-up; SKIP_LLAMA=1 skips llama.cpp
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
TOKS=${TOKS:-760,6511,314,9338,369}    # "The capital of France is"; PROMPT="text" tokenizes with llama-tokenize instead
NGEN=${NGEN:-128}; RUNS=${RUNS:-3}; CONFIGS=${CONFIGS:-"1:0 2:0 1:65536 1:32768 2:32768"}; PORT=${PORT:-8190}
tool() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
[ -f "$MTP" ] || { echo "MTP GGUF not found: $MTP"; exit 1; }
if [ -n "$PROMPT" ]; then   # llama-tokenize if built, else llama-server's /tokenize (CPU only, -ngl 0)
  TOKENIZE=$(tool llama-tokenize); TOKS=""
  [ -n "$TOKENIZE" ] && TOKS=$("$TOKENIZE" -m "$MODEL" -p "$PROMPT" --ids 2>/dev/null | tail -1 | tr -d '[] ')
  if [ -z "$TOKS" ] && SRV=$(tool llama-server) && [ -n "$SRV" ]; then
    "$SRV" -m "$MODEL" -ngl 0 -np 1 -c 512 --port $PORT --host 127.0.0.1 >/tmp/run_mtp_tok.log 2>&1 & TPID=$!
    for i in $(seq 1 240); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 0.5; done
    TOKS=$(python3 -c 'import json,sys; print(json.dumps({"content": sys.argv[1], "add_special": False}))' "$PROMPT" |
      curl -sf http://127.0.0.1:$PORT/tokenize -H 'Content-Type: application/json' -d @- |
      python3 -c 'import json,sys; print(",".join(str(t) for t in json.load(sys.stdin)["tokens"]))')
    kill $TPID 2>/dev/null; wait $TPID 2>/dev/null
  fi
  # last resort: serve.py's own tokenizer (checked 10/10 against llama.cpp in run_serve.sh)
  [ -n "$TOKS" ] && echo "tokenizer: llama.cpp" || { TOKS=$(cd "$HERE" && python3 -c 'import sys, serve
print(",".join(map(str, serve.Tokenizer(serve.gguf_meta(sys.argv[1])).encode(sys.argv[2]))))' "$MODEL" "$PROMPT" 2>/dev/null) && [ -n "$TOKS" ] && echo "tokenizer: serve.py (no llama-tokenize / llama-server)"; }
  [ -n "$TOKS" ] || { echo "FAIL: tokenizing the prompt failed (no llama-tokenize, llama-server /tokenize failed)"; exit 1; }
  echo "prompt ($(echo "$TOKS" | tr ',' '\n' | wc -l) tokens): ${PROMPT:0:60}"
fi
. "$HERE/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
START=$(date +%s); FAIL=0
run() { timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" "$NGEN" 1024 2>&1 | tr '\r' '\n' > "$1"; }
med() { python3 -c 'import statistics,sys; v=[float(x) for x in sys.argv[1:]]; print("%.2f" % statistics.median(v) if v else "n/a")' "$@"; }
echo "=== one-token engine (reference) ==="
BONSAI_REPEAT=$((RUNS + 1)) run "$HERE/mtp_base$LOGTAG.log" || { echo "one-token engine failed"; tail -5 "$HERE/mtp_base$LOGTAG.log"; exit 1; }
BASE_IDS=$(grep generated: "$HERE/mtp_base$LOGTAG.log" | sed 's/.*generated: //')
BASE_TPS=$(med $(grep -E 'run [0-9]+: decode' "$HERE/mtp_base$LOGTAG.log" | tail -n +2 | sed 's/.*(\([0-9.]*\) tok\/s.*/\1/'))
echo "one-token decode: median $BASE_TPS tok/s"
if [ -z "$SKIP_LLAMA" ] && SERVER=$(tool llama-server) && [ -n "$SERVER" ]; then
  "$SERVER" -m "$MODEL" -ngl 99 -np 1 -c 1024 --port $PORT --host 127.0.0.1 >/tmp/run_mtp_server.log 2>&1 & SPID=$!
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; sleep 0.5; done
  curl -s http://127.0.0.1:$PORT/completion -H 'Content-Type: application/json' \
    -d "{\"prompt\": [$TOKS], \"n_predict\": $NGEN, \"temperature\": 0, \"top_k\": 1, \"cache_prompt\": false, \"n_probs\": 2, \"ignore_eos\": true}" > "$HERE/mtp_llama$LOGTAG.json"
  kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
  echo -n "one-token vs llama.cpp: "; python3 "$HERE/compare_ids.py" "$BASE_IDS" "$HERE/mtp_llama$LOGTAG.json" | tail -1
fi
for cfg in $CONFIGS; do
  nd=${cfg%%:*}; dv=${cfg#*:}
  echo "=== MTP, $nd draft(s) per pass, draft vocab ${dv/#0/full} ==="
  BONSAI_MTP="$MTP" BONSAI_ND=$nd BONSAI_DRAFT_VOCAB=$dv BONSAI_REPEAT=$((RUNS + 1)) run "$HERE/mtp_nd${nd}_dv$dv$LOGTAG.log"
  RC=$?
  grep -E 'MTP layer|MTP pass|accepted|runs, token|FAIL|DIE|nvp\]' "$HERE/mtp_nd${nd}_dv$dv$LOGTAG.log" | grep -v 'run [2-9]' | head -12
  [ $RC = 0 ] || { echo "MTP ND=$nd FAILED (exit $RC; 124 = timeout)"; tail -5 "$HERE/mtp_nd${nd}_dv$dv$LOGTAG.log"; FAIL=1; continue; }
  IDS=$(grep generated: "$HERE/mtp_nd${nd}_dv$dv$LOGTAG.log" | sed 's/.*generated: //')
  TPS=$(med $(grep -E 'run [0-9]+: MTP decode' "$HERE/mtp_nd${nd}_dv$dv$LOGTAG.log" | tail -n +2 | sed 's/.*= \([0-9.]*\) tok\/s.*/\1/'))
  SAME=$(python3 -c 'import sys; a=sys.argv[1].split(","); b=sys.argv[2].split(","); n=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b))); print(n, len(b))' "$IDS" "$BASE_IDS")
  echo "MTP ND=$nd DV=$dv: $(grep -m1 'accepted tokens' "$HERE/mtp_nd${nd}_dv$dv$LOGTAG.log" | sed 's/.*mean/mean/')"
  echo "MTP ND=$nd DV=$dv: median $TPS tok/s vs one-token $BASE_TPS ($(python3 -c "print('%.2fx' % ($TPS / $BASE_TPS))" 2>/dev/null)); ids identical to the one-token engine for ${SAME% *}/${SAME#* } tokens"
  OK=0; [ "${SAME% *}" = "${SAME#* }" ] && OK=1
  # MTP verifies 2-3 columns per pass, so its sums run in another order than the one-token engine's: at a
  # near-tie the two engines can legitimately pick different tokens. The split counts as a near-tie only if
  # llama.cpp agrees with both up to it, its top 2 there are exactly the two picks, and their gap is < 0.1 nats
  # (T4 bundle v5: one-token and MTP split at position 32, gap 0.058; continuations then differ as expected)
  if [ $OK = 0 ] && [ -f "$HERE/mtp_llama$LOGTAG.json" ]; then
    TIE=$(python3 - "$IDS" "$BASE_IDS" "$HERE/mtp_llama$LOGTAG.json" <<'PY'
import json, sys
m = sys.argv[1].split(","); b = sys.argv[2].split(",")
pr = json.load(open(sys.argv[3])).get("completion_probabilities", [])
ref = [str(x["id"]) for x in pr]
p = next((i for i, (x, y) in enumerate(zip(m, b)) if x != y), None)
if p is None or p >= len(ref) or m[:p] != ref[:p]: print("no"); sys.exit()
tops = pr[p].get("top_logprobs") or []
if len(tops) < 2: print("no"); sys.exit()
gap = tops[0]["logprob"] - tops[1]["logprob"]
print(f"yes {p} {gap:.4f}" if {m[p], b[p]} == {str(tops[0]["id"]), str(tops[1]["id"])} and gap < 0.1 else f"no {p} {gap:.4f}")
PY
)
    case "$TIE" in yes*) set -- $TIE; echo "MTP ND=$nd DV=$dv vs one-token: near-tie split at position $2 (llama.cpp top-2 gap $3 nats; both picks are its top 2), later tokens diverge as expected"; OK=1;; esac
  fi
  if [ -f "$HERE/mtp_llama$LOGTAG.json" ]; then
    echo -n "MTP ND=$nd DV=$dv vs llama.cpp: "; python3 "$HERE/compare_ids.py" "$IDS" "$HERE/mtp_llama$LOGTAG.json" | tail -1 && OK=1
  fi
  [ $OK = 1 ] || { echo "MTP ND=$nd output differs from both the one-token engine and llama.cpp"; FAIL=1; }
done
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true
[ $FAIL = 0 ] && echo "MTP OK" || { echo "MTP FAILED"; exit 1; }
