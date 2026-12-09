#!/bin/bash
# MTP on the 9B PTQ1_0 repack (user order step 5, 2026-12-08: measure whether speculative decoding still helps once
# the PTQ1_0 decode path is fast). One agent, ptq1_cost.py (alternating config order): Q2_0 without / with MTP
# (1 draft, adaptive 1-2, slot ring) vs PTQ1_0 without / with MTP (1 draft on the one-slot state = PTQ1_0's default layout,
# 1 draft and adaptive on the slot ring). Reports tok/s, draft acceptance, prompt ms, ids (PTQ1_0 MTP with 1 draft must
# equal PTQ1_0 without MTP: the 2-column verify kernels are bit-identical per column; 2 drafts use the T<=8 GEMM).
# Env: M9Q2 / M9P / MTP9 (models), CONFIGS, ROUNDS (2), NGEN (256), OUT. ~15-20 min.
HERE="$(cd "$(dirname "$0")" && pwd)"; ENG="$HERE/../llmasm/bonsai"
MD=${MD:-$HOME/1060/models}
M9Q2=${M9Q2:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}; M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
export MTP9=${MTP9:-$MD/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
CONFIGS=${CONFIGS:-q2,q2_mtp1,q2_mtpa,dyn,mtp1,mtp1_r5,mtpa_r5}
OUT=${OUT:-$HOME/littlebit-runs/mtp-$(date -u +%Y%m%dT%H%M%SZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
for f in "$M9Q2" "$M9P" "$MTP9"; do [ -f "$f" ] || { echo "RESULT: FAIL (missing $f)"; exit 1; }; done
echo "== run_ptq1_mtp.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD); configs $CONFIGS; out $OUT"
. "$ENG/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_serve" "$ENG/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
timeout 3000 python3 "$HERE/ptq1_cost.py" --q2 "$M9Q2" --ptq1 "$M9P" --cubin "$ENG/bonsai_kernels.cubin" --configs "$CONFIGS" \
    --rounds "${ROUNDS:-2}" --ngen "${NGEN:-256}" --out "$OUT" --json "$OUT/mtp.json"; rc=$?
for c in ${CONFIGS//,/ }; do L="$OUT/cost_${c}_r0.log"; [ -f "$L" ] && echo "$c: $(grep -iE 'MTP layer|draft|ring|one-slot|DIE|error' "$L" | head -3 | cut -c1-200 | tr '\n' ' ')"; done
echo "RESULT: $([ $rc = 0 ] && echo DONE || echo FAIL) (rc $rc; out $OUT)"
