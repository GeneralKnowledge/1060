#!/bin/bash
# Kaggle T4 part of the paired benchmark. NOT RUN YET: goes into a Kaggle bundle only with the user's
# yes in the laptop runner thread. One T4 (CUDA_VISIBLE_DEVICES=0), ~25 min, needs Kaggle internet.
# Same host for every arm, so CPU and GPU pair cleanly:
#   1. CPU baselines on the Kaggle host (all workloads)
#   2. conventional CUDA (torch, preinstalled) on the T4, same inputs and seeds
#   3. our no-CUDA kernel on the T4 through nvt.h (the Turing twin of nvp.h, branch lm0s5x)
# Expects this repo at $GPULAB, the chess lab dir at $CHESSLAB, the poker lab at $POKERLAB, and nvt.h's
# kaggle dir at $NVT (experiments/llmasm/kaggle of the lm0s5x line). Nets come from npm (not committed).
set -euo pipefail
: "${GPULAB:?}" "${CHESSLAB:?}" "${POKERLAB:?}" "${NVT:?}"
OUT=${OUT:-/kaggle/working/gpulab}; mkdir -p "$OUT"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
pip install -q chess phevaluator==0.6.0 pokerkit==0.7.8 >/dev/null
NETS=$OUT/nets
if [ ! -f "$NETS/nn-37f18f62d772.nnue" ]; then
  (mkdir -p "$OUT/npm" && cd "$OUT/npm" && npm pack --silent stockfish@18.0.8 >/dev/null && tar xzf stockfish-18.0.8.tgz package/bin/stockfish-18-single.wasm)
  python3 "$CHESSLAB/e1/get_nets.py" "$OUT/npm/package/bin/stockfish-18-single.wasm" "$NETS"
fi
NET=$NETS/nn-37f18f62d772.nnue
DUMP=$GPULAB/results/search_evals_bench_d13.tsv.xz
COMMON=(--chesslab "$CHESSLAB" --net "$NET" --pokerlab "$POKERLAB" --search-dump "$DUMP")
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.sm --format=csv | tee "$OUT/gpu.txt"
python3 "$GPULAB/run_bench.py" --device cpu  "${COMMON[@]}" --out "$OUT/cpu_kaggle.json" 2>&1 | tee "$OUT/cpu.log"
python3 "$GPULAB/run_bench.py" --device cuda "${COMMON[@]}" --out "$OUT/gpu_t4_torch.json" 2>&1 | tee "$OUT/gpu.log"
python3 "$GPULAB/pascal/export_nnue.py" --chesslab "$CHESSLAB" --net "$NET" --search-dump "$DUMP" --out "$OUT/gnue"
gcc -O2 -Wall -Wno-unused-function -I"$NVT" -I"$NVT/../pascal" -DNVP_HEADER='"nvt.h"' -o "$OUT/nnue_t4" "$GPULAB/pascal/nnue_pascal.c"
NVP_WAIT_US=0 timeout 600 "$OUT/nnue_t4" "$OUT/gnue/weights.gnue" "$OUT/gnue/inputs.bin" "$OUT/gnue/expected.bin" \
  "$GPULAB/pascal/nnue_kernels_sm75.cubin" 1 8 32 128 512 2048 8192 32768 > "$OUT/nnue_t4.json" || echo "nnue_t4 exit $?"
cat "$OUT/nnue_t4.json"
python3 "$GPULAB/compare.py" --cpu "$OUT/cpu_kaggle.json" --gpu "$OUT/gpu_t4_torch.json" --pascal "$OUT/nnue_t4.json" \
  --search "$GPULAB/results/search_probe_cloudcpu.json" --tables "$GPULAB/results/poker_tables_cloudcpu.json" \
  --md "$OUT/REPORT.md"
