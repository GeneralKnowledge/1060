#!/bin/bash
# Merge wave 2 candidate gate (integration plan, 2026-12-13): ONE laptop bundle (~50-60 min, GPU to itself, no sudo,
# no downloads) for the trial merge onto gkdu7e of: wave 1b opt-ins (PR 36 RS=3, scheduler fixes, shared-tile
# run-time checks + CoW tools, Track A C64 diagnostic), PR 44 shared prefill (agent-mode default ON) + Qwen3-1.7B BF16
# stage 1, PR 39 tool runtime (serve.py `tools` passthrough), PR 43 per-64 scales (agent-mode Q2_0 default, LOSSY by
# user decision) with PR 33's quantized KV (opt-in). Nothing is merged by running it.
#   A  builds + CPU tests: serve.py plain / --agents 4 / --agents 2 --agent-policy, template_tools, shared-prefill
#      engine self-test, tool runtime + abilities + contracts tests, serve_absent_fields vs base           (~5 min)
#   B  wave_ab.py base vs merged on the GPU. Must be identical: plain9 (9B Q2_0+MTP), json9 (GEN S vs GEN C), ptq9,
#      plain27, agents9rev (agent mode with PR 43/44 defaults reverted). Expected to differ: agents9 (per-64, LOSSY,
#      user decision 12:48Z; bundle 3 quality = per-32)                                                  (~20 min)
#   S  spf_bench 16 agents x 4K, W1 + W2: shared prefill vs solo under the merged defaults (exact expected)  (~10-15 min)
#   D  merged agent splits: agent_split_probe (2-4) + wide_split_probe 8/16 twice (classes + run-to-run)    (~20 min)
# Output: ~/wave-runs/w2-<UTC>/{SUMMARY.md,*.log}. Exit = number of failed parts. PARTS="A B S D" (default).
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(git -C "$HERE" rev-parse --show-toplevel)"
BASE_REF=${BASE_REF:-origin/claude/project-thread-gkdu7e}
BASE=${BASE:-$HOME/1060-wave1-base}
OUT=${OUT:-$HOME/wave-runs/w2-$(date -u +%Y%m%dT%H%M%SZ)}
MD=${MD:-$HOME/1060/models}; export MD
PARTS=${PARTS:-"A B S D"}; on() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
mkdir -p "$OUT"; FAILS=0; S="$OUT/SUMMARY.md"
fail() { echo "FAIL: $*" | tee -a "$S"; FAILS=$((FAILS + 1)); }
ts() { date -u +%H:%M:%SZ; }
cd "$HERE"; . ./gpu_wait.sh
M9=${M9:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
git -C "$REPO" fetch -q origin "${BASE_REF#origin/}" || true
if [ -d "$BASE" ]; then git -C "$BASE" checkout -q --detach "$BASE_REF" || fail "base checkout"
else git -C "$REPO" worktree add -q --detach "$BASE" "$BASE_REF" || fail "base worktree"; fi
{ echo "# Merge wave 2 candidate gate ($(date -u +%FT%TZ))"; echo
  echo "merged $(git rev-parse --short HEAD) vs base $BASE_REF $(git -C "$BASE" rev-parse --short HEAD)"
  nvidia-smi --query-gpu=name,driver_version,memory.used,clocks.sm,clocks.mem,power.limit,temperature.gpu --format=csv,noheader; echo; } > "$S"

echo "== [$(ts)] builds"
CF="-O2 -Wall -Wno-unused-function"; B=0
for p in bonsai_serve bonsai_pascal q2_bench q8_bench tune_test ptq1_bench ra_bench shatt_test width_bench load_bench; do
  gcc $CF -o "$HERE/$p" "$HERE/$p.c" -lm 2> "$OUT/build_$p.log" || { B=1; fail "build merged $p"; }; done
gcc $CF -o "$BASE/experiments/llmasm/bonsai/bonsai_serve" "$BASE/experiments/llmasm/bonsai/bonsai_serve.c" -lm || { B=1; fail "build base bonsai_serve"; }
echo "builds: $([ $B = 0 ] && echo OK || echo FAILED)" >> "$S"
[ $B = 0 ] || { echo "FAILS=$FAILS" >> "$S"; cat "$S"; exit $FAILS; }

if on A; then
echo "== [$(ts)] A. CPU tests"
{ echo "## A. CPU tests"; echo '```'
  bash serve_selftest/run.sh 2>&1 | tail -1 | sed 's/^/selftest plain: /'
  AGENTS=4 PORT=8318 bash serve_selftest/run.sh 2>&1 | grep -E "^(FAIL|ALL|SOME)" | sed 's/^/selftest --agents 4: /'
  AGENTS=2 POLICY=1 PORT=8319 bash serve_selftest/run.sh 2>&1 | grep -E "^(FAIL|ALL|SOME)" | sed 's/^/selftest --agents 2 --agent-policy: /'
  timeout 120 python3 serve_selftest/template_tools.py 2>&1 | tail -1 | sed 's/^/template_tools: /'
  bash "$REPO/experiments/uio/spf_selftest/run.sh" 2>&1 | tail -1 | sed 's/^/spf_selftest: /'
  (cd "$REPO/experiments/tooluse" && timeout 600 python3 -m unittest -q test_runtime test_contracts 2>&1 | tail -1 | sed 's/^/tooluse: /')
  (cd "$REPO/experiments/tooluse/abilities" && timeout 600 python3 -m unittest -q test_abilities 2>&1 | tail -1 | sed 's/^/abilities: /')
  (cd "$REPO/experiments/contracts" && python3 -m unittest -q tests.test_conformance 2>&1 | tail -1 | sed 's/^/contracts: /'
   timeout 900 python3 serve_absent_fields.py --repo "$REPO" --baseline "$BASE_REF" --candidate WORKTREE 2>&1 | grep -E "^(PASS|FAIL|ALL|SOME|  first)")
  echo '```'; echo; } >> "$S" 2>&1
grep -E "^(selftest|template_tools|spf_selftest|tooluse|abilities|contracts).*(FAIL|SOME|Error)|^FAIL |^SOME FAIL" "$S" && fail "CPU tests"
fi

if on B; then
echo "== [$(ts)] B. wave_ab base vs merged"
gpu_wait
timeout 3600 python3 ./wave_ab.py --configs ${AB_CONFIGS:-plain9,json9,ptq9,plain27,agents9rev,agents9} --base "$BASE/experiments/llmasm/bonsai" \
  --merged "$HERE" --out "$OUT/wave_ab.json" --logdir "$OUT" > "$OUT/wave_ab.log" 2>&1
{ echo "## B. Default requests, base vs merged"; echo '```'; grep -E "^(INFO|SKIP|FAIL|AB|RESULT)" "$OUT/wave_ab.log"; echo '```'
  echo "Must be identical: plain9, json9 (GEN S vs GEN C), ptq9, plain27, agents9rev. agents9 may differ (PR 43 per-64, LOSSY, user decision)."; echo; } >> "$S"
grep -E "^FAIL" "$OUT/wave_ab.log" && fail "wave_ab server/request failure"
grep -E "^AB (plain9|json9|ptq9|plain27|agents9rev):.*DIFF" "$OUT/wave_ab.log" && fail "a must-be-identical config differs"
fi

if on S; then
echo "== [$(ts)] S. shared prefill under merged defaults"
gpu_wait
timeout 2400 python3 ./spf_bench.py --model "$M9" --agents 16 --ctx 4096 --gen 48 --parts "W1 W2" > "$OUT/spf.log" 2>&1 || fail "spf_bench exit $?"
{ echo "## S. Shared prefill (16 agents x 4K, W1 + W2)"; echo '```'; sed -n '/^== summary/,$p' "$OUT/spf.log" | head -40
  grep -E "^  CHECK|^RESULT" "$OUT/spf.log" | tail -12; echo '```'; echo; } >> "$S"
grep -q "^RESULT: PASS" "$OUT/spf.log" || fail "spf_bench not PASS"
fi

if on D; then
echo "== [$(ts)] D. merged agent splits"
gpu_wait
timeout 1500 python3 ./agent_split_probe.py --model "$M9" > "$OUT/probe.log" 2>&1
for r in 1 2; do gpu_wait; timeout 1800 python3 ./wide_split_probe.py --model "$M9" > "$OUT/widesplit_$r.log" 2>&1; done
{ echo "## D. Agent splits (merged defaults: per-64 + shared prefill), report only"; echo '```'
  grep -E "^(SPLIT|RESULT)" "$OUT/probe.log" | tail -12
  for r in 1 2; do echo "-- widesplit run $r"; grep -E "^(INFO width|SPLIT|STATE|RESULT)" "$OUT/widesplit_$r.log" | tail -40; done
  a=$(grep -E "^SPLIT width" "$OUT/widesplit_1.log" | sort); b=$(grep -E "^SPLIT width" "$OUT/widesplit_2.log" | sort)
  echo "run to run: $([ "$a" = "$b" ] && echo SAME || echo DIFFERENT)"; echo '```'
  echo "(the 0.1-nat line also fails on gkdu7e: wave 1 w1-20261213T121523Z; judge kind and determinism, not the count)"; echo; } >> "$S"
fi

echo "FAILS=$FAILS" >> "$S"
cat "$S"
exit $FAILS
