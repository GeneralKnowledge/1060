#!/bin/bash
# Paged K/V for the agent engine (BONSAI_AGENT_PAGED=1, opt-in): one bundled laptop run, ~12-18 minutes.
#   0  CPU self-tests (serve.py, multi_bench, scale_bench, paged_bench against the protocol fakes)
#   1  build bonsai_serve
#   2  paged_bench: A contiguous reference (8 x 8K: all at once, staggered joins, shared-prefix pair, two-turn live
#      continuation) -> B paged, same jobs, ids must be exact -> C paged with a pool of one agent's context
#      (requests wait for blocks), ids exact -> D 16 agents x 16K paged (does not fit contiguous), together vs alone
# Env: MODEL, GEN (128), CAP_AGENTS (16), CAP_CTX (16384), SKIP (letters of paged_bench parts). Log: paged_runs/<time>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$HERE/paged_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_paged.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
G=${GEN:-128}
echo "== 0. CPU self-tests"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null; ST=0
FAKE="python3 $HERE/serve_selftest/fake_agents.py"
bash "$HERE/serve_selftest/run.sh" | tail -1 | sed 's/^/selftest serve.py: /' || ST=1
AGENTS=4 bash "$HERE/serve_selftest/run.sh" | grep -E "^(FAIL|ALL|SOME)" | sed 's/^/selftest serve.py --agents 4: /' || ST=1
python3 "$HERE/scale_bench.py" --model "$T/tiny.gguf" --agents 8 --gen 40 --engine "$FAKE" | grep RESULT | sed 's/^/selftest scale_bench: /' || ST=1
python3 "$HERE/paged_bench.py" --model "$T/tiny.gguf" --agents 8 --gen 40 --engine "$FAKE" | grep RESULT | sed 's/^/selftest paged_bench: /' || ST=1
rm -rf "$T"; [ $ST = 0 ] || { echo "RESULT: FAIL (self-test)"; exit 1; }
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. paged_bench"
timeout 2400 python3 "$HERE/paged_bench.py" --model "$MODEL" --agents 8 --ctx 8192 --gen "$G" \
  --cap-agents "${CAP_AGENTS:-16}" --cap-ctx "${CAP_CTX:-16384}" --skip "${SKIP:-}"; RC=$?
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC)"
