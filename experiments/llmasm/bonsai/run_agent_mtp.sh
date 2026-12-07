#!/bin/bash
# One-draft MTP per agent (BONSAI_AGENT_MTP=1) vs plain agents, 1-3 agents: ~10-15 minutes.
#   0  CPU self-test (mtp_bench against the protocol fake)
#   1  build bonsai_serve
#   2  mtp_bench 3 agents x 4K, 256 tokens each: plain reference + speed, MTP exact vs plain (uniform kernels) + speed,
#      acceptance; summary table (aggregate tok/s, per-agent median, MTP / best plain)
# Env: MODEL, MTP (the MTP GGUF), GEN (256), DV (draft vocabulary, 32768; 0 = full). Log: agent_mtp_runs/<time>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
OUT="$HERE/agent_mtp_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_agent_mtp.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
[ -f "$MTP" ] || { echo "RESULT: FAIL (missing $MTP)"; exit 1; }
echo "== 0. CPU self-test"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
timeout 300 python3 "$HERE/mtp_bench.py" --model "$T/tiny.gguf" --mtp "$T/tiny.gguf" --agents 3 --gen 20 --engine "python3 $HERE/serve_selftest/fake_agents.py" | grep RESULT | sed 's/^/selftest mtp_bench: /' || { echo "RESULT: FAIL (self-test)"; exit 1; }
rm -rf "$T"
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. mtp_bench, 3 agents x 4K"
DVE=""; [ "${DV:-32768}" != 0 ] && DVE="BONSAI_DRAFT_VOCAB=${DV:-32768}"
env $DVE BONSAI_AGENT_CKPT=0 timeout 2400 python3 "$HERE/mtp_bench.py" --model "$MODEL" --mtp "$MTP" --agents 3 --ctx 4096 --gen "${GEN:-256}"; RC=$?
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC)"
