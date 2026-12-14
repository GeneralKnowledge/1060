#!/bin/bash
# UIO full-weight benchmark, stage 1: Qwen3-1.7B BF16 in our no-CUDA engine (plain, single agent). ~5-10 min.
#   1  build qwen3_bf16 (cubin committed: bf16_kernels.cubin, NVRTC 12.6, sm_61)
#   2  3 chat prompts x 128 tokens, plain (separate q/k/v, gate/up launches): ids vs the fp32 reference
#      (exact / near-tie / genuine), decode tok/s and GB/s of weights
#   3  same with QWEN3_FUSE=1 (fused launches): ids must equal plain; speed
#   4  QWEN3_HASH=1 on prompt 0, plain vs fused: logits hashes over every position must be equal (bit-identical)
# Compare with stage 0 (stock llama.cpp BF16: tg128 38.2 tok/s fa1, 37.0 fa0; pp512 862).
# Env: MODEL (~/1060/models/qwen3-1.7b/Qwen3-1.7B-BF16.gguf). Log: ~/uio-runs/stage1-<UTC>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/qwen3-1.7b/Qwen3-1.7B-BF16.gguf}
OUT=${OUT:-$HOME/uio-runs/stage1-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "== run_stage1.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null)"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL: run run_stage0.sh first)"; exit 1; }
. "$HERE/../../llmasm/bonsai/gpu_wait.sh" 2>/dev/null && gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/qwen3_bf16" "$HERE/qwen3_bf16.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
BIN="$HERE/qwen3_bf16"; CUBIN="$HERE/bf16_kernels.cubin"; REF="$HERE/ref_fp32.json"
ids() { python3 -c "import json,sys;print(','.join(map(str,json.load(open('$REF'))['runs'][$1]['prompt_ids'])))"; }
FAILS=0
for fuse in 0 1; do
  echo "== $([ $fuse = 1 ] && echo '3. fused launches' || echo '2. plain') (QWEN3_FUSE=$fuse)"
  for i in 0 1 2; do
    o=$(QWEN3_FUSE=$fuse timeout 300 "$BIN" "$MODEL" "$CUBIN" "$(ids $i)" 128 2048 2>&1); rc=$?
    echo "$o" | grep -E "weights uploaded|decode|prompt|launches|K/V" | sed "s/^/  p$i: /"
    g=$(echo "$o" | sed -n 's/.*generated: //p')
    [ $rc != 0 ] || [ -z "$g" ] && { echo "  p$i: FAILED rc $rc"; echo "$o" | tail -5; FAILS=$((FAILS+1)); continue; }
    echo "$g" > "$OUT/ids_fuse${fuse}_p$i.txt"
    echo "  p$i vs fp32 reference: $(python3 "$HERE/compare_ref.py" "$REF" $i "$g")"
  done
done
for i in 0 1 2; do cmp -s "$OUT/ids_fuse0_p$i.txt" "$OUT/ids_fuse1_p$i.txt" && echo "  p$i: fused ids = plain ids" || { echo "  p$i: fused ids DIFFER from plain"; FAILS=$((FAILS+1)); }; done
echo "== 4. logits hash, prompt 0, 64 tokens"
h0=$(QWEN3_HASH=1 QWEN3_FUSE=0 timeout 600 "$BIN" "$MODEL" "$CUBIN" "$(ids 0)" 64 2048 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
h1=$(QWEN3_HASH=1 QWEN3_FUSE=1 timeout 600 "$BIN" "$MODEL" "$CUBIN" "$(ids 0)" 64 2048 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
echo "  plain $h0 / fused $h1: $([ -n "$h0" ] && [ "$h0" = "$h1" ] && echo bit-identical || echo DIFFERENT)"
[ -n "$h0" ] && [ "$h0" = "$h1" ] || FAILS=$((FAILS+1))
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo FAIL) ($FAILS failures; out $OUT)"
