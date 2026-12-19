#!/bin/bash
# Merge wave 3 candidate gate (Workbench plan, user review 2026-12-15 11:22Z). The trial (xbco12) = gkdu7e + PR 45 (w13grz:
# M1 guard, PF_NARROW=1 default single-stream, B1/K2 opt-in) + ic3som f29fdaa (STA variable-width tiles, default when STA
# is on) + 4wmynb e9db5de (SPF/FOLLOW pool-pressure fix) + harness folders (capability PR 47, refusal 8k2ylt without weight
# patches) + agent mode back to per-32 (exact) by default. GPU only, no sudo, ~1 h 50 min. Laptop GPU run = authoritative.
#   B  pre-merge baseline vs trial, same prompts, greedy, fresh server per side (wave_ab.py). MUST be identical:
#        plain9n0 / ptq9n0 (trial with PF_NARROW=0), agents9x32 (per-32 both), agents9x64 (per-64 both), json9.
#      REPORT only: plain9 / ptq9 / plain27 (trial defaults: narrow prompt passes, near-ties allowed by PR 45's decision),
#        plain27n0 (27B 3-4 column prompt passes go through the M1 guard: exact per column, may differ from gkdu7e g8w4).
#   K  shatt_test: 64-row tile and variable-width tiles bit-identical to k_attn_tp in every case.                (~5 min)
#   P  memory pressure: run_recycle.sh part 1 (16 agents, private ~6K docs, ~100K prompt tokens through a smaller pool:
#      arms independent / follow / SPF, every agent exact vs solo) + part 2 twice (W1 16 agents shared document,
#      follow and SPF arms, recycling) = repeated allocation, reclamation and reuse of SPF entries; engine 0-token takes
#      counted (the 4wmynb bug).                                                                                (~45 min)
#   T  shatt_stress.py stress recycle,replace,midsplit with STA on (VW default) under a 300 MiB pool: exact vs solo. (~15 min)
# Output: ~/wave-runs/w3-<UTC>/SUMMARY.md. Exit = failed parts. PARTS="B K P T" (default).
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
BASE_REF=${BASE_REF:-origin/claude/project-thread-gkdu7e}
BASE=${BASE:-$HOME/1060-wave1-base}
OUT=${OUT:-$HOME/wave-runs/w3-$(date -u +%Y%m%dT%H%M%SZ)}
MD=${MD:-$HOME/1060/models}; export MD
PARTS=${PARTS:-"B K P T"}; on() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
mkdir -p "$OUT"; FAILS=0; S="$OUT/SUMMARY.md"
fail() { echo "FAIL: $*" | tee -a "$S"; FAILS=$((FAILS + 1)); }
ts() { date -u +%H:%M:%SZ; }
cd "$HERE"; . ./gpu_wait.sh
M9=${M9:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
git -C "$REPO" fetch -q origin "${BASE_REF#origin/}" || true
if [ -d "$BASE" ]; then git -C "$BASE" checkout -q --detach "$BASE_REF" || fail "base checkout"
else git -C "$REPO" worktree add -q --detach "$BASE" "$BASE_REF" || fail "base worktree"; fi
{ echo "# Merge wave 3 candidate gate ($(date -u +%FT%TZ))"; echo
  echo "trial $(git rev-parse --short HEAD) vs base $BASE_REF $(git -C "$BASE" rev-parse --short HEAD)"
  echo "cubin sha256 trial $(sha256sum bonsai_kernels.cubin | cut -c1-16) base $(sha256sum "$BASE/experiments/llmasm/bonsai/bonsai_kernels.cubin" | cut -c1-16)"
  echo "model $(basename "$M9") sha256 $(sha256sum "$M9" | cut -c1-16)"
  nvidia-smi --query-gpu=name,driver_version,memory.used,clocks.sm,clocks.mem,power.limit,temperature.gpu --format=csv,noheader; echo; } > "$S"

CF="-O2 -Wall -Wno-unused-function"; B=0
for p in bonsai_serve shatt_test; do gcc $CF -o "$HERE/$p" "$HERE/$p.c" -lm 2> "$OUT/build_$p.log" || { B=1; fail "build trial $p"; }; done
gcc $CF -o "$BASE/experiments/llmasm/bonsai/bonsai_serve" "$BASE/experiments/llmasm/bonsai/bonsai_serve.c" -lm || { B=1; fail "build base bonsai_serve"; }
echo "builds: $([ $B = 0 ] && echo OK || echo FAILED)" >> "$S"
[ $B = 0 ] || { echo "FAILS=$FAILS" >> "$S"; cat "$S"; exit $FAILS; }

if on B; then
echo "== [$(ts)] B. baseline vs trial"
MUST="plain9n0,ptq9n0,agents9x32,agents9x64,json9"; REP="plain9,ptq9,plain27,plain27n0"
gpu_wait; timeout 5400 python3 wave_ab.py --base "$BASE/experiments/llmasm/bonsai" --configs "$MUST,$REP" \
  --out "$OUT/wave_ab.json" --logdir "$OUT" > "$OUT/wave_ab.log" 2>&1
{ echo "## B. pre-merge baseline (gkdu7e) vs trial, same prompts, greedy"; echo '```'; grep -E "^(AB|INFO|FAIL|SKIP|RESULT)" "$OUT/wave_ab.log"; echo '```'; echo; } >> "$S"
for c in ${MUST//,/ }; do
  grep -qE "^AB $c: .*DIFF" "$OUT/wave_ab.log" && fail "B $c differs from gkdu7e (must be identical)"
  grep -qE "^AB $c:" "$OUT/wave_ab.log" || fail "B $c did not report"
done
grep -qE "^FAIL " "$OUT/wave_ab.log" && fail "B server or request failures"
grep -E "^AB ($(echo $REP | tr , '|')):" "$OUT/wave_ab.log" | grep -q DIFF && echo "B report-only configs: differences listed above (classify before any claim)" >> "$S"
fi

if on K; then
echo "== [$(ts)] K. shared-tile kernel test"
gpu_wait; REPS=${REPS:-10} timeout 900 ./shatt_test bonsai_kernels.cubin > "$OUT/shatt_test.log" 2>&1; rc=$?
{ echo "## K. shatt_test (A = k_attn_tp, B = 64-row tile, C = variable width)"; echo '```'; grep -E "PASS|FAIL|identical|differ|RESULT" "$OUT/shatt_test.log" | tail -30 | cut -c1-300; echo '```'; echo; } >> "$S"
[ $rc = 0 ] || fail "K shatt_test rc $rc"
fi

if on P; then
echo "== [$(ts)] P. agents under K/V pool pressure (recycling, SPF reuse)"
gpu_wait; PARTS=1 bash "$REPO/experiments/uio/run_recycle.sh" > "$OUT/recycle1.log" 2>&1; r1=$?
gpu_wait; PARTS=2 ARMS2="C D" bash "$REPO/experiments/uio/run_recycle.sh" > "$OUT/recycle2a.log" 2>&1; r2=$?
gpu_wait; PARTS=2 ARMS2="C D" bash "$REPO/experiments/uio/run_recycle.sh" > "$OUT/recycle2b.log" 2>&1; r3=$?
{ echo "## P. memory pressure: 16 agents through a recycled pool"; echo '```'
  for f in recycle1 recycle2a recycle2b; do echo "-- $f"; grep -E "CHECK|exact|RESULT|RECYCLE DONE|Traceback" "$OUT/$f.log" | head -40 | cut -c1-300; done; echo '```'; echo; } >> "$S"
for f in recycle1 recycle2a recycle2b; do
  n=$(grep -c "^RESULT: PASS" "$OUT/$f.log"); m=$(grep -c "^RESULT:" "$OUT/$f.log")
  [ "$n" -ge 1 ] && [ "$n" = "$m" ] || fail "P $f: not every arm exact vs solo (RESULT lines $n PASS of $m)"
  d=$(sed -n 's/^== run_recycle.sh .* out //p' "$OUT/$f.log" | head -1)
  z=$(cat "$d"/eng_*.txt 2>/dev/null | grep -c "took the 0-token prefix")
  echo "$f: engine 0-token takes $z ($d)" >> "$S"; [ "$z" = 0 ] || fail "P $f: $z 0-token takes (reclaimed entry handed out)"
done
fi

if on T; then
echo "== [$(ts)] T. STA under pool pressure"
gpu_wait; BONSAI_AGENT_SHATT=1 timeout 3600 python3 ./shatt_stress.py --model "$M9" --parts stress --stress recycle,replace,midsplit \
  --dump-ids "$OUT/stress_ids.json" > "$OUT/stress.log" 2>&1; rc=$?
{ echo "## T. shatt_stress (STA on, variable-width default, 300 MiB pool)"; echo '```'; grep -E "PASS|FAIL|exact|RESULT|sh_" "$OUT/stress.log" | tail -30 | cut -c1-300; echo '```'; echo; } >> "$S"
[ $rc = 0 ] && grep -q "^RESULT: DONE" "$OUT/stress.log" || fail "T shatt_stress rc $rc / not DONE"
fi

echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
