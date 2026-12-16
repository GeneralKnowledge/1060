#!/bin/bash
# Merge wave 1 candidate (integration plan, 2026-12-13): ONE laptop bundle (~50-60 min, GPU to itself, no sudo,
# no downloads) that checks the merged tree (this checkout) against the base gkdu7e. Nothing is merged by running it.
#   A  build every C tool + CPU self-tests (serve.py plain, --agents 4, --agents 2 --agent-policy) + contracts tests
#      + serve_absent_fields.py (fake engine; single mode is EXPECTED to show GEN C vs GEN S from PR 31)   (~4 min)
#   B  wave_ab.py: same default requests on base vs merged servers, real GPU: 9B Q2_0+MTP, 9B --agents 4,
#      9B PTQ1_0, 27B PTQ1_0 (table prompts fresh+repeat, a stream, 2 JSON-schema requests = GEN C)    (~20-25 min)
#   C  ra_bench on the MERGED cubin (rebuilt once from merged sources; NVRTC renumbers k_ptq1ra* registers between
#      builds): every ra/rs kernel exact vs its reference, set + add                                       (~5 min)
#   D  agent splits on the merged engine: agent_split_probe.py (2-4 agents) + wide_split_probe.py (8/16),
#      each split classified near-tie or genuine                                                           (~20 min)
#      D runs wide_split_probe on the BASE tree too, same session, so each split is labelled old (also on gkdu7e)
#      or new (merge); the split INFO lines (top-2 gaps, logit differences) go into the summary.
#   R  run-to-run check: wide_split_probe --widths 8 twice on each tree; are W8 splits the same run to run?     (~15 min)
# PARTS="A B C D" (default). Rerun after w1-20261213T055834Z: PARTS="B D" (~35-45 min; A and C passed).
# Output: ~/wave-runs/w1-<UTC>/{SUMMARY.md,*.log}. Exit = number of failed parts.
# Not in this bundle (they run from their own branches' bundles): run_sched_all/run_sched4 (scheduler), run_shatt_val
# (shared-tile §5c), run_ra_paired (PR 36), run_lvnarrow/run_mtp3 (Track A, test cubin).
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
BASE_REF=${BASE_REF:-origin/claude/project-thread-gkdu7e}
BASE=${BASE:-$HOME/1060-wave1-base}
OUT=${OUT:-$HOME/wave-runs/w1-$(date -u +%Y%m%dT%H%M%SZ)}
MD=${MD:-$HOME/1060/models}; export MD
PARTS=${PARTS:-"A B C D"}; on() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
mkdir -p "$OUT"; FAILS=0; S="$OUT/SUMMARY.md"
fail() { echo "FAIL: $*" | tee -a "$S"; FAILS=$((FAILS + 1)); }
ts() { date -u +%H:%M:%SZ; }
cd "$HERE"; . ./gpu_wait.sh
{ echo "# Merge wave 1 candidate check ($(date -u +%FT%TZ))"; echo
  echo "merged $(git rev-parse --short HEAD) vs base $BASE_REF $(git rev-parse --short $BASE_REF 2>/dev/null)"
  nvidia-smi --query-gpu=name,driver_version,memory.used,clocks.sm,clocks.mem,power.limit,temperature.gpu --format=csv,noheader; echo; } > "$S"

echo "== [$(ts)] A. builds + CPU tests"
git -C "$REPO" fetch -q origin "${BASE_REF#origin/}" || true
if [ -d "$BASE" ]; then git -C "$BASE" checkout -q --detach "$BASE_REF" || fail "base checkout"
else git -C "$REPO" worktree add -q --detach "$BASE" "$BASE_REF" || fail "base worktree"; fi
CF="-O2 -Wall -Wno-unused-function"; B=0
for p in bonsai_serve bonsai_pascal q2_bench q8_bench tune_test ptq1_bench ra_bench shatt_test width_bench load_bench; do
  gcc $CF -o "$HERE/$p" "$HERE/$p.c" -lm 2> "$OUT/build_$p.log" || { B=1; fail "build merged $p"; }; done
gcc $CF -o "$BASE/experiments/llmasm/bonsai/bonsai_serve" "$BASE/experiments/llmasm/bonsai/bonsai_serve.c" -lm || { B=1; fail "build base bonsai_serve"; }
if on A; then
{ echo "## A. Builds + CPU tests"; echo '```'
  echo "builds: $([ $B = 0 ] && echo OK || echo FAILED)"
  bash serve_selftest/run.sh 2>&1 | tail -1 | sed 's/^/selftest plain: /'
  AGENTS=4 PORT=8318 bash serve_selftest/run.sh 2>&1 | grep -E "^(FAIL|ALL|SOME)" | sed 's/^/selftest --agents 4: /'
  AGENTS=2 POLICY=1 PORT=8319 bash serve_selftest/run.sh 2>&1 | grep -E "^(FAIL|ALL|SOME)" | sed 's/^/selftest --agents 2 --agent-policy: /'
  (cd "$REPO/experiments/contracts" && python3 -m unittest -q tests.test_conformance 2>&1 | tail -1 | sed 's/^/contracts: /'
   python3 stamp_versions.py | sed 's/^/versions: /'
   timeout 900 python3 serve_absent_fields.py --repo "$REPO" --baseline "$BASE_REF" --candidate WORKTREE 2>&1 | grep -E "^(PASS|FAIL|ALL|SOME|  first)")
  echo '```'; echo "(serve_absent_fields single mode: GEN C vs GEN S is PR 31's JSON fast path, expected; B checks the texts on the GPU)"; echo; } >> "$S" 2>&1
grep -E "selftest.*(FAIL|SOME)|contracts: FAIL" "$S" && fail "CPU tests"
else echo "builds: $([ $B = 0 ] && echo OK || echo FAILED) (part A tests skipped)" >> "$S"; fi
[ $B = 0 ] || { echo "FAILS=$FAILS" >> "$S"; cat "$S"; exit $FAILS; }

if on B; then
echo "== [$(ts)] B. wave_ab base vs merged (real GPU)"
gpu_wait
timeout 3600 python3 ./wave_ab.py ${AB_CONFIGS:+--configs $AB_CONFIGS} --base "$BASE/experiments/llmasm/bonsai" --merged "$HERE" --out "$OUT/wave_ab.json" \
  --logdir "$OUT" > "$OUT/wave_ab.log" 2>&1 || fail "wave_ab exit $?"
{ echo "## B. Default requests, base vs merged"; echo '```'; grep -E "^(INFO|SKIP|FAIL|AB|RESULT)" "$OUT/wave_ab.log"; echo '```'
  echo "(json9 = merged tree, GEN S (BONSAI_JSON_GREEDY=0) as 'base' vs default GEN C)"; echo; } >> "$S"
fi

if on C; then
echo "== [$(ts)] C. ra_bench merged cubin"
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
if [ -f "$M9P" ]; then
  gpu_wait
  REPS=${REPS:-20} ROUNDS=${ROUNDS:-3} timeout 1200 ./ra_bench "$M9P" bonsai_kernels.cubin > "$OUT/ra_bench.txt" 2>&1 || fail "ra_bench exit $?"
  { echo "## C. ra/rs kernels on the merged cubin"; echo '```'; grep -E "^(ALL|SOME|FAIL|exact|MISMATCH)|mismatch" "$OUT/ra_bench.txt" | head -40; echo '```'; echo; } >> "$S"
  grep -q "^ALL OK" "$OUT/ra_bench.txt" || fail "ra_bench not ALL OK"
else echo "## C. skipped: $M9P not found" >> "$S"; fi
fi

if on D; then
echo "== [$(ts)] D. agent splits, base and merged engines, same session"
M9=${M9:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
if on A || [ -n "${PROBE:-}" ]; then
  gpu_wait
  timeout 1500 python3 ./agent_split_probe.py --model "$M9" > "$OUT/probe.log" 2>&1 || fail "agent_split_probe exit $?"
fi
gpu_wait
timeout 1800 python3 ./wide_split_probe.py --model "$M9" > "$OUT/widesplit.log" 2>&1 || echo "merged wide_split_probe exit $?" >> "$S"
gpu_wait
(cd "$BASE/experiments/llmasm/bonsai" && timeout 1800 python3 ./wide_split_probe.py --model "$M9") > "$OUT/widesplit_base.log" 2>&1 || echo "base wide_split_probe exit $?" >> "$S"
{ echo "## D. Agent splits"; echo '```'
  [ -f "$OUT/probe.log" ] && grep -E "^(SPLIT|RESULT)" "$OUT/probe.log" | tail -10
  for f in widesplit_base widesplit; do echo "-- $f"; grep -E "^(INFO width|SPLIT|STATE|RESULT)" "$OUT/$f.log" | tail -40; done
  echo '```'
  echo "old/new: a merged split with the same width/agent/token/picks in widesplit_base is pre-existing (gkdu7e)"
  python3 - "$OUT/widesplit_base.log" "$OUT/widesplit.log" <<'PY'
import re, sys
def splits(f):
    try: return {m.group(1): m.group(2) for m in (re.match(r"SPLIT width (\d+ agent \d+ \S+@\d+: alone \d+ vs \d+): (.*)", l) for l in open(f)) if m}
    except OSError: return {}
b, m = splits(sys.argv[1]), splits(sys.argv[2])
new = [k for k in m if k not in b]
gen_new = [k for k in new if "GENUINE" in m[k]]
print(f"merged splits {len(m)}, also on base {len(m) - len(new)}, new {len(new)} (new genuine {len(gen_new)})")
for k in new: print(f"  NEW {k}: {m[k]}")
for k in b:
    if k not in m: print(f"  GONE (base only) {k}: {b[k]}")
print("D VERDICT:", "no new genuine split" if not gen_new else "NEW GENUINE SPLIT(S): merge changed the agent path")
PY
  echo; } >> "$S"
grep -q "NEW GENUINE" "$S" && fail "new genuine agent split vs base"
fi

if on R; then
echo "== [$(ts)] R. W8 split sets run to run"
M9=${M9:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
for t in base merged; do for r in 1 2; do
  d="$HERE"; [ $t = base ] && d="$BASE/experiments/llmasm/bonsai"
  gpu_wait
  (cd "$d" && timeout 1200 python3 ./wide_split_probe.py --model "$M9" --widths 8) > "$OUT/w8_${t}_$r.log" 2>&1
done; done
{ echo "## R. W8 split sets, two runs per tree"; echo '```'
  for t in base merged; do
    a=$(grep -E "^SPLIT width" "$OUT/w8_${t}_1.log" | sort); b=$(grep -E "^SPLIT width" "$OUT/w8_${t}_2.log" | sort)
    echo "$t run1: $(echo "$a" | grep -c .) splits; run2: $(echo "$b" | grep -c .); $([ "$a" = "$b" ] && echo "SAME run to run" || echo "DIFFERENT run to run")"
    grep -E "^SPLIT width" "$OUT/w8_${t}_1.log" "$OUT/w8_${t}_2.log" | sed "s|$OUT/||"
  done; echo '```'; echo; } >> "$S"
fi

echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
