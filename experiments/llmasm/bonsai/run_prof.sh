#!/bin/bash
# Where a lockstep pass's time goes at 1-16 agents (BONSAI_AGENT_PROFILE=1, APROF): ~8-12 minutes.
#   0  CPU self-test (prof_bench against the protocol fake)
#   1  build bonsai_serve
#   2  prof_bench 16 agents x 4K (BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=0): passes timed launch by launch at
#      widths 1/2/4 (mat-vec), 4/8/12/16 (GEMM exact width and 16-column tiles), 8 agents on long documents;
#      summary: GPU us and wall ms per pass, host ms, weight GB/s, prep, DeltaNet and attention per agent
#   3  kernel_audit: registers / occupancy of the decode-pass kernels (static, from the cubin)
# Env: MODEL, GEN (48). Log: prof_runs/<time>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$HERE/prof_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
set -o pipefail
echo "== run_prof.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
echo "== 0. CPU self-test"
T=$(mktemp -d); python3 "$HERE/serve_selftest/make_gguf.py" "$T/tiny.gguf" >/dev/null
timeout 300 python3 "$HERE/prof_bench.py" --model "$T/tiny.gguf" --agents 16 --gen 20 --engine "python3 $HERE/serve_selftest/fake_agents.py" | grep RESULT | sed 's/^/selftest prof_bench: /' || { echo "RESULT: FAIL (self-test)"; exit 1; }
rm -rf "$T"
. "$HERE/gpu_wait.sh"; gpu_wait
echo "== 1. build"
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
echo "== 2. prof_bench, 16 agents x 4K"
BONSAI_AGENT_CKPT=0 BONSAI_PREFIX_SLOTS=0 timeout 1800 python3 "$HERE/prof_bench.py" --model "$MODEL" --agents 16 --ctx 4096 --gen "${GEN:-48}"; RC=$?
echo "== 3. kernel_audit (decode-pass kernels)"
python3 "$HERE/kernel_audit.py" "$HERE/bonsai_kernels.cubin" --only 'k_q2g16w4_set$|k_q2g8_set$|k_q2c[1-4]_set$|k_cdelta_ip_t|k_attn_t$|k_qk_rope_t$|k_attn_combine_t|k_prep_cols3|k_topk|k_mb_accept_t|k_embed_cols' || true
echo "RESULT: $([ $RC = 0 ] && echo PASS || echo FAIL) (rc $RC)"
