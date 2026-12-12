#!/bin/bash
# Two closing items for the GTX 1060 engine (user plan 2026-12-08 23:22Z), one laptop run, ~25-30 min:
#   tile   PTQ1_0 prompt GEMM with 32-token tiles (decode each weight block once for 32 tokens instead of 16, no
#          expanded copy): ptq1_bench on the 9B repack's tensor roles, k_ptq1h16r2w4 (T 16, today's default) vs
#          k_ptq1h32r1w4 / r2w4 / r2w2 (T 32), from a test cubin (ptq1_h32_test.cubin; the served cubin is untouched).
#          Compare tok/s-equiv (tokens per second of GEMM time). Only if a 32-token tile wins clearly is it worth the
#          engine change (32-token prompt passes).
#   splits the mixed-width agent differences classified: wide_split_probe on multi_bench's 4 prompts, widths 2-4, 256
#          tokens, engine logits at each split (near-tie / genuine numeric / genuine with large logit gaps = state
#          suspect), plus state checks (alone on another slot = alone; each width run twice = identical). PTQ1_0 with
#          today's defaults, Q2_0 as the control.
# Env: M9Q2 / M9P, PARTS ("tile splits"), OUT.
HERE="$(cd "$(dirname "$0")" && pwd)"; ENG="$HERE/../llmasm/bonsai"
MD=${MD:-$HOME/1060/models}
M9Q2=${M9Q2:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}; M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
PARTS=${PARTS:-tile splits}
OUT=${OUT:-$HOME/littlebit-runs/final-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "== run_ptq1_final.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD); parts: $PARTS; out $OUT"
. "$ENG/gpu_wait.sh"; gpu_wait
cd "$ENG" || exit 1
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm || { echo "RESULT: FAIL (build)"; exit 1; }
RC=0
for part in $PARTS; do case $part in
  tile)
    gcc -O2 -Wall -Wno-unused-function -o ptq1_bench ptq1_bench.c -lm || { echo "FAIL ptq1_bench build"; RC=1; continue; }
    echo "== tile: GEMM T 16 vs 32 (9B PTQ1_0 roles)"
    GEMM_ONLY=k_ptq1h16r2w4,k_ptq1h32r1w4,k_ptq1h32r2w4,k_ptq1h32r2w2 NO_COARSE=1 REPS=30 timeout 1500 ./ptq1_bench "$M9P" ptq1_h32_test.cubin \
        blk.0.attn_qkv.weight blk.0.attn_gate.weight blk.0.ssm_out.weight blk.0.ffn_gate.weight blk.0.ffn_up.weight blk.0.ffn_down.weight \
        blk.3.attn_q.weight blk.3.attn_output.weight > "$OUT/tile.txt" 2>&1 || { echo "FAIL ptq1_bench exit $?"; RC=1; }
    grep -E "^== |^tensor|blk\.|k_ptq1g16w4 |k_ptq1h16r2w4 |k_ptq1h32" "$OUT/tile.txt" | grep -vE "k_ptq1(_r|d_|v_|t_|c2|vc2)" | cut -c1-200
    ;;
  splits)
    for fm in ptq1 q2; do
      M=$M9P; [ $fm = q2 ] && M=$M9Q2
      echo "== splits $fm"
      timeout 1800 python3 ./wide_split_probe.py --model "$M" --prompt-set multi --widths 2,3,4 --gen 256 --agent-ctx 4096 --repeat > "$OUT/splits-$fm.log" 2>&1 || RC=1
      grep -E "^(STATE|SPLIT|INFO|RESULT|prompts)|Traceback|Error|FAIL" "$OUT/splits-$fm.log" | cut -c1-260
    done ;;
  *) echo "unknown part $part"; RC=1 ;;
esac; done
echo "RESULT: $([ $RC = 0 ] && echo DONE || echo FAIL) (rc $RC; out $OUT)"
