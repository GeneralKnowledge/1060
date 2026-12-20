#!/bin/bash
# Poker-only T4 rerun (kaggle run 1's torch poker arm crashed on an int64 matmul, fixed in
# workloads/poker_hands.py). Same steps as run_t4.sh's poker parts: CPU baselines on this host first,
# then the torch poker benchmark on BOTH T4s at once (the same workloads on each: a cross-device
# repeatability check), then compare.py. Expects GPULAB, CHESSLAB, POKERLAB (CHESSLAB unused but kept).
set -euo pipefail
: "${GPULAB:?}" "${POKERLAB:?}"
OUT=${OUT:-/kaggle/working/gpulab}; mkdir -p "$OUT"
pip install -q phevaluator==0.6.0 pokerkit==0.7.8 >/dev/null
COMMON=(--pokerlab "$POKERLAB" --equity-spots 16384 --equity-samples 48 256)
nvidia-smi --query-gpu=index,name,driver_version,temperature.gpu,clocks.sm --format=csv | tee "$OUT/gpu.txt"
NG=$(nvidia-smi -L | wc -l); echo "GPUs: $NG" | tee -a "$OUT/gpu.txt"
nvidia-smi --query-gpu=timestamp,index,temperature.gpu,utilization.gpu,clocks.sm,power.draw --format=csv,noheader -lms 1000 \
  > "$OUT/gpu_monitor.csv" 2>/dev/null & MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT
CUDA_VISIBLE_DEVICES= python3 "$GPULAB/run_bench.py" --device cpu --only poker "${COMMON[@]}" --out "$OUT/cpu_kaggle_poker.json" 2>&1 | tee "$OUT/cpu.log"
CUDA_VISIBLE_DEVICES= python3 "$GPULAB/poker_table_baseline.py" --pokerlab "$POKERLAB" --workers 1 2 4 \
  --out "$OUT/poker_tables_kaggle.json" 2>&1 | tee "$OUT/tables.log"
if [ "${NG:-1}" -ge 2 ]; then GS="0 1"; else GS="0"; echo "WARNING: one GPU only"; fi
PIDS=""
for g in $GS; do
  CUDA_VISIBLE_DEVICES=$g python3 "$GPULAB/run_bench.py" --device cuda --only poker "${COMMON[@]}" \
    --out "$OUT/gpu_t4_poker_g$g.json" > "$OUT/gpu_poker_g$g.log" 2>&1 & PIDS="$PIDS $!"
done
for p in $PIDS; do wait $p || echo "torch poker exit $?"; done
tail -n 15 "$OUT"/gpu_poker_g*.log
GPUS=(); for g in $GS; do GPUS+=("$OUT/gpu_t4_poker_g$g.json"); done
python3 "$GPULAB/compare.py" --cpu "$OUT/cpu_kaggle_poker.json" --gpu "${GPUS[@]}" \
  --tables "$OUT/poker_tables_kaggle.json" --md "$OUT/REPORT.md" | tee "$OUT/gates.txt"
echo "done: $OUT/REPORT.md"
