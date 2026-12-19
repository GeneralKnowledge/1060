#!/usr/bin/env bash
# Pre-registered held-out evaluation v1 (PREREG_v1.md): five arms on the 1,920 eval items outside core, which no
# earlier run has touched. Everything below is fixed before the run; nothing is tuned after seeing its results.
#
#   A  K0.first       Bonsai as first run: greedy, original token caps
#   B  K0             same, 4x caps (A's replies that hit the cap, continued at 4x: identical under greedy decoding)
#   C  K0-sys.v3      Python tool (all tasks but IFEval) + code repair loop, 4x caps
#   D  K0-think       thinking on, 4x thinking caps (first pass 8 x 8K agents, cut replies continued on 4 x 16K)
#   E  K0-policy.v1   policy_v1.json through the Workbench path (question.py): per task the configuration chosen on
#                     core, plus 8 answers + independent checker for ZebraLogic and code; greedy single answers
#                     that B/C/D already produced with identical settings are reused, not regenerated
#
#   RUN=prereg-v1-... experiments/capability/run_prereg.sh          (resumable: rerun the same line after a crash)
#   PARTS="A B C D E" (default) to run a subset in order
#   SMOKE=1 experiments/capability/run_prereg.sh   # 3 DEV items per task through all five arms (~30-45 min)
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -n "${SMOKE:-}" ]; then   # plumbing check on DEV items (never held-out ones): 3 per task, all five arms
  export RUN="${RUN:-prereg-smoke-$(date -u +%Y%m%dT%H%MZ)}" TIER=dev PER_TASK="${PER_TASK:-3}" CAP_NO_TOOL_TASKS=ifeval
else
  [ -n "${PER_TASK:-}" ] && { echo "RESULT: FAIL (PER_TASK would touch held-out items outside the registered run; use SMOKE=1)"; exit 2; }
  export RUN="${RUN:-prereg-v1-$(date -u +%Y%m%dT%H%MZ)}" TIER=heldout CAP_NO_TOOL_TASKS=ifeval
fi
PRIV="${PRIVATE:-$HOME/capability-private/$RUN}"
PARTS="${PARTS:-A B C D E}"
FAILS=0
step() { echo; echo "######## prereg $RUN part $1  $(date -u +%H:%M:%S)"; }
has() { case " $PARTS " in *" $1 "*) return 0 ;; esac; return 1; }
cap() { "$HERE/run_capability.sh" 2>&1 | tee -a "$PRIV/prereg.log" | sed -n '/PASTE BACK FROM HERE/,$p' | grep -E "RESULT|STOP|sandbox" ; }
mkdir -p "$HERE/runs" "$PRIV"
if has A; then step A
  ARMS=K0 BUDGET_MULT=1 AGENT_CTX=8192 cap || FAILS=$((FAILS + 1))
  cp "$PRIV/gen_K0.jsonl" "$PRIV/gen_K0.first.jsonl"
  cp "$HERE/runs/$RUN/manifest_K0.json" "$HERE/runs/$RUN/manifest_K0.first.json"
  cp "$HERE/runs/$RUN/meta_K0.json" "$HERE/runs/$RUN/meta_K0.first.json" 2>/dev/null
fi
if has B; then step B; ARMS=K0 ONLY_TRUNCATED=1 BUDGET_MULT=4 AGENT_CTX=8192 MAX_CAP=5888 cap || FAILS=$((FAILS + 1)); fi
if has C; then step C; ARMS=K0-sys.v3 BUDGET_MULT=4 AGENT_CTX=8192 MAX_CAP=5888 cap || FAILS=$((FAILS + 1)); fi
if has D; then step D
  ARMS=K0-think BUDGET_MULT=1 AGENT_CTX=8192 cap || FAILS=$((FAILS + 1))
  ARMS=K0-think ONLY_TRUNCATED=1 BUDGET_MULT=4 AGENTS=4 AGENT_CTX=16384 MAX_CAP=14080 cap || FAILS=$((FAILS + 1))
fi
if has E; then step E; ARMS=K0-policy.v1 BUDGET_MULT=4 AGENT_CTX=8192 MAX_CAP=5888 cap || FAILS=$((FAILS + 1)); fi
echo; echo "==================== PASTE BACK FROM HERE ===================="
PY="${CACHE:-$HOME/capability-cache}/venv/bin/python"
export CAP_IFEVAL_DIR="${CACHE:-$HOME/capability-cache}/ifeval_code"
[ -f "$PRIV/gen_K0.first.jsonl" ] && "$PY" "$HERE/eval_capability.py" grade --arm K0.first --items "${CACHE:-$HOME/capability-cache}/items" \
  --tier "$TIER" ${LIMIT_TASKS:+--tasks "$LIMIT_TASKS"} --private "$PRIV" --out "$HERE/runs/$RUN" >/dev/null
# paired comparisons two ways: every arm vs the first run (A), then every arm vs the policy (E)
"$PY" "$HERE/eval_capability.py" summarize --out "$HERE/runs/$RUN" --ref K0-policy.v1 >/dev/null 2>&1 \
  && mv "$HERE/runs/$RUN/SUMMARY.md" "$HERE/runs/$RUN/SUMMARY_vs_policy.md"
"$PY" "$HERE/eval_capability.py" summarize --out "$HERE/runs/$RUN" --ref K0.first >/dev/null && cat "$HERE/runs/$RUN/SUMMARY.md"
[ -f "$HERE/runs/$RUN/SUMMARY_vs_policy.md" ] && { echo; echo "## paired vs the policy arm (E)"; grep -E "^\| " "$HERE/runs/$RUN/SUMMARY_vs_policy.md" | head -14; }
echo "policy sha256: $(sha256sum "$HERE/policy_v1.json" | cut -c1-16)  prereg sha256: $(sha256sum "$HERE/PREREG_v1.md" | cut -c1-16)"
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo "FAIL ($FAILS)") (run $RUN, full log $PRIV/prereg.log)"
