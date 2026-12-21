#!/usr/bin/env bash
# Bonsai capability benchmark v1, laptop bundle: K0 (original Bonsai-2-9B Q2_0) and K3 (the pure-ternary gyr edit
# from the refusal study) on the frozen benchmark, served by our no-CUDA engine in throughput mode (8 agents).
# Greedy; K0 and K3 thinking off (the refusal study's settings), K0-think thinking on with 4x max_tokens.
# Estimated ~35-40 min per thinking-off arm and 2-3 h for K0-think on the core tier (3-4 h in all).
#
#   experiments/capability/run_capability.sh                     # core tier, arms K0 K3 K0-think
#   ARMS="K0 K0-think" TIER=core experiments/capability/run_capability.sh
#   LIMIT_TASKS=gsm8k,math500 ARMS=K0 ...                        # a subset of tasks
#   SAMPLES=8 TEMPERATURE=0.7 TIER=dev PER_TASK=40 LIMIT_TASKS=gsm8k,mbppplus,zebra ARMS=K0   # Track 1: k
#                                                                  # samples per item, then selection.py (first /
#                                                                  # majority / verifier / oracle)
#   RUN=<run> ONLY_TRUNCATED=1 BUDGET_MULT=4 ...                   # rerun only replies that hit max_tokens, with a
#                                                                  # bigger budget (greedy: same prefix, continued)
#
# Arms: K0 = original GGUF; K3 = refusal-study K3 (rebuilt from its patch if missing); a suffix -think turns
# thinking on (max_tokens x4); a suffix -sys adds the system helpers (Python tool, code repair loop; system.py),
# e.g. K0-sys or K0-think-sys. TIER=dev runs the dev pool (for tuning and gap finding). Env: MODEL, K3 (path), TIER core|full, AGENTS (8), AGENT_CTX (4096; 8192 for
# -think arms), CACHE (~/capability-cache), PRIVATE (resume a run's replies), RUN (resume a run dir), FORCE=1.
# Replies stay in ~/capability-private/<run>; the repo gets per-item pass/fail and the summary (runs/<run>/).
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
BON="$ROOT/experiments/llmasm/bonsai"
TS=$(date -u +%Y%m%dT%H%M%SZ)
RUN="${RUN:-$TS}"
OUT="$HERE/runs/$RUN"; PRIV="${PRIVATE:-$HOME/capability-private/$RUN}"
CACHE="${CACHE:-$HOME/capability-cache}"; VENV="$CACHE/venv"
ARMS="${ARMS:-K0 K3 K0-think}"; TIER="${TIER:-core}"; AGENTS="${AGENTS:-8}"
PORT="${PORT:-8197}"; URL="http://127.0.0.1:$PORT"
ORIG_SHA=1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d
K3_SHA=87ece1dfdba3cb02223bcd90870c21acfa411b5cd111795ce4c6d06c1e5f0a86
mkdir -p "$OUT" "$PRIV" "$CACHE"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_capability.sh $(date -u +%FT%TZ) git $(git -C "$ROOT" rev-parse --short HEAD) arms '$ARMS' tier $TIER out $OUT"

# ---- python env (pinned) + frozen items
# SETUP_DONE=1 (run_prereg.sh, after its first arm of a slice): skip pip, item rebuild, self-test and the model hash,
# which that first arm just did; the sandbox check still runs every time
if [ -z "${SETUP_DONE:-}" ]; then
if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV" || { echo "RESULT: FAIL (python3 -m venv; sudo apt install python3-venv)"; exit 2; }
fi
"$VENV/bin/pip" install -q pyarrow==22.0.0 sympy==1.14.0 nltk==3.9.2 langdetect==1.0.9 immutabledict==4.2.2 \
  absl-py==2.3.1 numpy || { echo "RESULT: FAIL (pip)"; exit 2; }
"$VENV/bin/python" -c "import nltk; nltk.download('punkt_tab', quiet=True)" || true
PY="$VENV/bin/python"
"$PY" "$HERE/build_bench.py" --cache "$CACHE" || { echo "RESULT: FAIL (benchmark items differ or download failed)"; exit 3; }
fi
PY="$VENV/bin/python"
export CAP_IFEVAL_DIR="$CACHE/ifeval_code"
# model-written code (MBPP+ grading, the -sys arm, selection) runs only inside a bubblewrap sandbox that passes its
# isolation check (host files hidden, /usr read-only, no home, no network); no rlimits-only fallback
"$PY" -c "import sys; sys.path.insert(0, '$HERE'); import tasks; ok, why = tasks.sandbox_check(); print('sandbox:', why); sys.exit(0 if ok else 1)" \
  || { echo "RESULT: FAIL (no working bubblewrap sandbox: model-written code will not run; sudo apt install bubblewrap)"; exit 4; }
[ -z "${SETUP_DONE:-}" ] && { "$PY" "$HERE/selftest.py" --cache "$CACHE" | tail -12 || { echo "RESULT: FAIL (grader self-test)"; exit 3; }; }

# ---- models
if [ -z "${MODEL:-}" ]; then
  for d in "$ROOT/models" "$HOME/1060/models"; do
    [ -f "$d/Ternary-Bonsai-2-9B-Q2_0.gguf" ] && { MODEL="$d/Ternary-Bonsai-2-9B-Q2_0.gguf"; break; }; done
fi
[ -f "${MODEL:-}" ] || { echo "RESULT: FAIL (original Ternary-Bonsai-2-9B-Q2_0.gguf not found; set MODEL)"; exit 2; }
[ -n "${SETUP_DONE:-}" ] || [ "$(sha256sum "$MODEL" | cut -d' ' -f1)" = "$ORIG_SHA" ] || { echo "RESULT: FAIL ($MODEL is not the original Q2_0)"; exit 2; }
K3="${K3:-$HOME/refusal-cache/Ternary-Bonsai-2-9B-K3-gyr-m0.3-Q2_0.gguf}"
if [[ " $ARMS " == *" K3"* ]] && { [ ! -f "$K3" ] || [ "$(sha256sum "$K3" | cut -d' ' -f1)" != "$K3_SHA" ]; }; then
  echo "##### building K3 from the refusal study's patch (branch claude/project-thread-8k2ylt)"
  W="$CACHE/k3-src"; rm -rf "$W"; mkdir -p "$W" "$(dirname "$K3")"
  git -C "$ROOT" fetch -q origin claude/project-thread-8k2ylt && \
    git -C "$ROOT" archive FETCH_HEAD experiments/refusal/surgery | tar -x -C "$W" && \
    (cd "$W/experiments/refusal/surgery" && python3 make_k3.py apply "$MODEL" packs/k3_gyr_m0.3.patch.xz "$K3") || \
    { echo "RESULT: FAIL (K3 build)"; exit 3; }
fi

# ---- engine
source "$BON/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$BON/bonsai_serve" "$BON/bonsai_serve.c" -lm || { echo "RESULT: FAIL (engine build)"; exit 3; }
{ echo "date_utc: $(date -u +%FT%TZ)"; echo "lab_commit: $(git -C "$ROOT" rev-parse HEAD)"; echo "model: $MODEL"
  echo "k3: $K3"; nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv; free -m; } > "$OUT/env.txt" 2>&1
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader -lms 5000 \
  >> "$OUT/gpu.csv" 2>/dev/null & SMI=$!
SP=
stop() {
  [ -n "$SP" ] && { kill $SP 2>/dev/null; wait $SP 2>/dev/null; }; SP=
  for i in $(seq 1 30); do pgrep -x bonsai_serve >/dev/null || break; sleep 1; done; sleep 2
}
trap 'stop; kill $SMI 2>/dev/null' EXIT
FAILS=0
for arm in $ARMS; do
  base="${arm%%.*}"; sys=; think=; pol=                                         # K0-sys.v2: ".v2" only names a rerun
  [ "${base%-policy}" != "$base" ] && { pol="--policy $HERE/${POLICY:-policy_v1.json}"; base="${base%-policy}"; }   # -policy: Workbench path
  [ "${base%-sys}" != "$base" ] && { sys=--system; base="${base%-sys}"; }     # -sys: Python tool + code repair loop
  [ "${base%-think}" != "$base" ] && { think=--think; base="${base%-think}"; }
  case $base in K0) M="$MODEL" ;; K3) M="$K3" ;; *) echo "unknown arm $arm"; FAILS=$((FAILS + 1)); continue ;; esac
  ctx="${AGENT_CTX:-$([ -n "$think$sys$pol" ] && echo 8192 || echo 4096)}"
  log="$PRIV/server_$arm.log"
  echo "##### arm $arm: $(basename "$M"), $AGENTS agents x $ctx, think ${think:-off}  $(date -u +%H:%M:%S)"
  python3 "$BON/serve.py" --model "$M" --agents "$AGENTS" --agent-ctx "$ctx" --port "$PORT" > "$log" 2>&1 & SP=$!
  ok=
  for i in $(seq 1 600); do curl -sf "$URL/health" >/dev/null && { ok=1; break; }; kill -0 $SP 2>/dev/null || break; sleep 1; done
  [ -z "$ok" ] && { echo "arm $arm: server did not start"; tail -20 "$log"; FAILS=$((FAILS + 1)); stop; continue; }
  "$PY" "$HERE/eval_capability.py" run --url "$URL" --arm "$arm" --items "$CACHE/items" --tier "$TIER" \
    ${LIMIT_TASKS:+--tasks "$LIMIT_TASKS"} ${PER_TASK:+--per-task "$PER_TASK"} ${CHUNK:+--chunk "$CHUNK"} ${SEED_FROM:+--seed-from "$SEED_FROM"} --samples "${SAMPLES:-1}" --temperature "${TEMPERATURE:-0}" --private "$PRIV" --out "$OUT" --np "$AGENTS" $think $sys $pol \
    ${ONLY_TRUNCATED:+--only-truncated} --budget-mult "${BUDGET_MULT:-1}" --max-cap "${MAX_CAP:-$([ -n "${ONLY_TRUNCATED:-}" ] && echo $((ctx - 2304)) || echo 0)}" \
    --note "serve.py --agents $AGENTS --agent-ctx $ctx" || FAILS=$((FAILS + 1))
  grep -E "Traceback|DIE|admission" "$log" | tail -3
  stop
done
echo; echo "==================== PASTE BACK FROM HERE ===================="
echo "run: $OUT (replies: $PRIV)  max GPU temp: $(cut -d, -f5 "$OUT/gpu.csv" 2>/dev/null | sort -n | tail -1)"
"$PY" "$HERE/eval_capability.py" summarize --out "$OUT" --ref "$(echo $ARMS | cut -d' ' -f1)" >/dev/null && cat "$OUT/SUMMARY.md"
if [ "${SAMPLES:-1}" -gt 1 ]; then
  for arm in $ARMS; do
    echo; echo "## selection, arm $arm (k=$SAMPLES, T=${TEMPERATURE:-0})"
    "$PY" "$HERE/selection.py" --items "$CACHE/items" --private "$PRIV" --arm "$arm" --tier "$TIER" --out "$OUT" || FAILS=$((FAILS + 1))
  done
fi
echo "wrong answers kept for the failure profile: $(cat "$PRIV"/failures_*.jsonl 2>/dev/null | wc -l) (in $PRIV/failures_<arm>.jsonl)"
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo "FAIL ($FAILS)") (out $OUT)"
