#!/usr/bin/env bash
# Pre-registered held-out evaluation v1 (PREREG_v1.md), in 36 fixed slices of about an hour each. Every slice runs
# all five arms on its own questions (position j % 36 == i in every task), so each hour exercises the whole pipeline
# and a fault shows up in the first slice, not after a day. Slices only report health (errors, cap hits, budget
# stops, checker trouble, progress), never accuracy: results are read once, at the end (FINAL=1).
#
#   A  K0.first       Bonsai simply asked: greedy, original token caps
#   B  K0             A's replies, with the ones cut at the cap continued at 4x caps (= a 4x run under greedy)
#   C  K0-sys.v3      Python tool (all tasks but IFEval) + code repair loop, 4x caps
#   D  K0-think       thinking, 4x thinking caps (first pass 8 x 8K agents, cut replies continued on 4 x 16K)
#   E  K0-policy.v1   policy_v1.json through the Workbench path (question.py)
#
#   RUN=prereg-v1 CHUNK=0 experiments/capability/run_prereg.sh    # slice 0 of 36 (~1 h); then CHUNK=1, 2, ... 35
#   RUN=prereg-v1 FINAL=1 experiments/capability/run_prereg.sh     # after all 36: the pre-registered analysis
#   SMOKE=1 experiments/capability/run_prereg.sh                    # 2 DEV questions per task, all arms (~20-30 min)
# A slice is resumable: rerun the same line after a crash (finished questions are kept).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
N=36
export CAP_NO_TOOL_TASKS=ifeval
if [ -n "${SMOKE:-}" ]; then   # plumbing check on DEV questions only (never held-out ones)
  export RUN="${RUN:-prereg-smoke-$(date -u +%Y%m%dT%H%MZ)}" TIER=dev PER_TASK="${PER_TASK:-2}" CHUNK="0/1"
else
  [ -n "${PER_TASK:-}" ] && { echo "RESULT: FAIL (PER_TASK would touch held-out questions outside the registered slices)"; exit 2; }
  export RUN="${RUN:-prereg-v1}" TIER=heldout
  if [ -z "${FINAL:-}" ]; then
    [[ "${CHUNK:-}" =~ ^[0-9]+$ ]] && [ "$CHUNK" -lt $N ] || { echo "RESULT: FAIL (set CHUNK=0..$((N - 1)) or FINAL=1)"; exit 2; }
    export CHUNK="$CHUNK/$N"
  fi
fi
CACHE="${CACHE:-$HOME/capability-cache}"
PRIV="${PRIVATE:-$HOME/capability-private/$RUN}"
OUT="$HERE/runs/$RUN"
PY="$CACHE/venv/bin/python"
export CAP_IFEVAL_DIR="$CACHE/ifeval_code"
mkdir -p "$PRIV" "$OUT"
FAILS=0
T0=$(date +%s)
cap() { echo "## $* $(date -u +%H:%M:%S)" >> "$PRIV/prereg.log"
        env "$@" "$HERE/run_capability.sh" >> "$PRIV/prereg.log" 2>&1
        local rc=$?; tail -40 "$PRIV/prereg.log" | grep -E "^RESULT|STOP|sandbox" | tail -2
        [ $rc = 0 ] && tail -3 "$PRIV/prereg.log" | grep -q "RESULT: PASS"; }
if [ -z "${FINAL:-}" ]; then
  echo "######## $RUN slice ${CHUNK} tier $TIER  start $(date -u +%H:%M:%S)"
  cap ARMS=K0.first BUDGET_MULT=1 AGENT_CTX=8192 || FAILS=$((FAILS + 1))
  cap SETUP_DONE=1 ARMS=K0 SEED_FROM=K0.first ONLY_TRUNCATED=1 BUDGET_MULT=4 AGENT_CTX=8192 MAX_CAP=5888 || FAILS=$((FAILS + 1))
  cap SETUP_DONE=1 ARMS=K0-sys.v3 BUDGET_MULT=4 AGENT_CTX=8192 MAX_CAP=5888 || FAILS=$((FAILS + 1))
  cap SETUP_DONE=1 ARMS=K0-think BUDGET_MULT=1 AGENT_CTX=8192 || FAILS=$((FAILS + 1))
  cap SETUP_DONE=1 ARMS=K0-think ONLY_TRUNCATED=1 BUDGET_MULT=4 AGENTS=4 AGENT_CTX=16384 MAX_CAP=14080 || FAILS=$((FAILS + 1))
  cap SETUP_DONE=1 ARMS=K0-policy.v1 BUDGET_MULT=4 AGENT_CTX=8192 MAX_CAP=5888 || FAILS=$((FAILS + 1))
  echo; echo "==================== PASTE BACK FROM HERE ===================="
  echo "slice $CHUNK of $RUN: $(( ($(date +%s) - T0) / 60 )) min, max GPU temp $(cut -d, -f5 "$OUT/gpu.csv" 2>/dev/null | sort -n | tail -1)"
  "$PY" "$HERE/chunk_health.py" --items "$CACHE/items" --private "$PRIV" --tier "$TIER" --chunk "$CHUNK" \
    ${PER_TASK:+--per-task "$PER_TASK"} --arms K0.first K0 K0-sys.v3 K0-think K0-policy.v1 || FAILS=$((FAILS + 1))
  echo "policy sha256 $(sha256sum "$HERE/policy_v1.json" | cut -c1-16), prereg sha256 $(sha256sum "$HERE/PREREG_v1.md" | cut -c1-16)"
  echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo "FAIL ($FAILS step(s); details in $PRIV/prereg.log)")"
  exit 0
fi
# FINAL: the pre-registered analysis, once every slice is done
echo "==================== PASTE BACK FROM HERE ===================="
"$PY" "$HERE/chunk_health.py" --items "$CACHE/items" --private "$PRIV" --tier "$TIER" --chunk "0/1" \
  --arms K0.first K0 K0-sys.v3 K0-think K0-policy.v1 | sed -n '1,9p'
for arm in K0.first K0 K0-sys.v3 K0-think K0-policy.v1; do
  "$PY" "$HERE/eval_capability.py" grade --arm "$arm" --items "$CACHE/items" --tier "$TIER" --private "$PRIV" --out "$OUT" >/dev/null
done
"$PY" "$HERE/eval_capability.py" summarize --out "$OUT" --ref K0-policy.v1 >/dev/null && mv "$OUT/SUMMARY.md" "$OUT/SUMMARY_vs_policy.md"
"$PY" "$HERE/eval_capability.py" summarize --out "$OUT" --ref K0.first >/dev/null && cat "$OUT/SUMMARY.md"
echo; echo "## paired vs the policy arm (E)"; grep -E "^\| " "$OUT/SUMMARY_vs_policy.md" | head -14
echo "RESULT: FINAL done ($OUT)"
