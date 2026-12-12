#!/usr/bin/env bash
# Per-layer KV sensitivity on the K8/V4 baseline (user 2026-12-12: K8/V4 Lloyd-Max V = baseline for mixed-precision work).
# Leave-one-out: K8/V4 on every attention layer except one (that layer stays fp16). The KL / PPL recovered by
# keeping layer i in fp16 = that layer's share of the K8/V4 error -> candidates for 8-bit V / fp16 in a mixed cache.
# Plan: prose@32768 teacher-forced, window 1024 (~40-50 min on the laptop). Opt-in env only; defaults untouched.
set -u; FORCE=${FORCE:-0}
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
[ -f "$MODEL" ] || MODEL=$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf
[ -f "$MODEL" ] || { echo "RESULT: FAIL (no 9B model at $MODEL)"; exit 1; }
OUT=${OUT:-$HERE/kvq_runs/layers-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
echo "== run_kvq_layers.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) model $MODEL out $OUT"
. "$HERE/gpu_wait.sh"; gpu_wait
SERVE=${SERVE:-$HERE/bonsai_serve}
[ "$SERVE" = "$HERE/bonsai_serve" ] && { gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }; }
EV="python3 $HERE/kv8_eval.py --model $MODEL --serve $SERVE"
B="KV=8,VB=4,K=tok+rot,V=g32+lm+rot"
NA=${NA:-8}   # attention layers of the 9B (32 layers, every 4th)
CFG=("fp16:" "k8v4lm:$B")
for i in $(seq 0 $((NA - 1))); do
  l=$(seq 0 $((NA - 1)) | grep -vx "$i" | paste -sd+ -)
  CFG+=("k8v4lm_fp$i:$B,LAYERS=$l+m")
done
PLAN=${PLAN:-"prose@32768:tf"}
echo "== ${#CFG[@]} configs, $PLAN"
$EV --out "$OUT" run --plan "$PLAN" --window 1024 --configs "${CFG[@]}"
$EV --dir "$OUT" report --plan "$PLAN" --window 1024 > /dev/null
cat "$OUT/SUMMARY.md" | head -40
