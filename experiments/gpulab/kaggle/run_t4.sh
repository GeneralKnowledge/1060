#!/bin/bash
# Kaggle T4 x2 part of the paired benchmark (user go 2026-12-19 22:24Z: "include it in the next bundle";
# standing rule: always use both T4s). ~30-40 min, needs Kaggle internet (pip, npm).
# Same host for every arm, so CPU and GPU pair cleanly:
#   1. CPU baselines on the Kaggle host, nothing else running: all workloads + poker table scaling
#      (workers 1/2/4, PokerKit stays on CPU)
#   2. conventional CUDA (torch, preinstalled), both T4s at once: GPU 0 = chess NNUE (positions/s),
#      GPU 1 = poker (equity spots/s at 1..16,384 simultaneous tables first; policy and hand eval after)
#   3. our no-CUDA kernel through nvt.h, both T4s at once: GPU 0 = real-search set, GPU 1 = Gate A edge set
# Expects this repo at $GPULAB, the chess lab dir at $CHESSLAB (nnuec/, e1/get_nets.py), the poker lab
# at $POKERLAB, and nvt.h's dir at $NVT (experiments/llmasm/kaggle, lm0s5x line). Nets come from npm.
set -euo pipefail
: "${GPULAB:?}" "${CHESSLAB:?}" "${POKERLAB:?}" "${NVT:?}"
OUT=${OUT:-/kaggle/working/gpulab}; mkdir -p "$OUT"
pip install -q chess phevaluator==0.6.0 pokerkit==0.7.8 >/dev/null
NETS=$OUT/nets
if [ ! -f "$NETS/nn-37f18f62d772.nnue" ]; then
  (mkdir -p "$OUT/npm" && cd "$OUT/npm" && npm pack --silent stockfish@18.0.8 >/dev/null && tar xzf stockfish-18.0.8.tgz package/bin/stockfish-18-single.wasm)
  python3 "$CHESSLAB/e1/get_nets.py" "$OUT/npm/package/bin/stockfish-18-single.wasm" "$NETS"
fi
NET=$NETS/nn-37f18f62d772.nnue
echo "37f18f62d772f3107e1d6aaca3898c130c3c86f2ab63e6555fbbca20635a899d  $NET" | sha256sum -c --quiet
DUMP=$GPULAB/results/search_evals_bench_d13.tsv.xz
COMMON=(--chesslab "$CHESSLAB" --net "$NET" --pokerlab "$POKERLAB" --search-dump "$DUMP"
        --equity-spots 16384 --equity-samples 48 256)
nvidia-smi --query-gpu=index,name,driver_version,temperature.gpu,clocks.sm --format=csv | tee "$OUT/gpu.txt"
NG=$(nvidia-smi -L | wc -l); echo "GPUs: $NG" | tee -a "$OUT/gpu.txt"
nvidia-smi --query-gpu=timestamp,index,temperature.gpu,utilization.gpu,clocks.sm,power.draw --format=csv,noheader -lms 1000 \
  > "$OUT/gpu_monitor.csv" 2>/dev/null & MON=$!
trap 'kill $MON 2>/dev/null || true' EXIT

# 1. CPU baselines (alone on the host)
CUDA_VISIBLE_DEVICES= python3 "$GPULAB/run_bench.py" --device cpu "${COMMON[@]}" --out "$OUT/cpu_kaggle.json" 2>&1 | tee "$OUT/cpu.log"
CUDA_VISIBLE_DEVICES= python3 "$GPULAB/poker_table_baseline.py" --pokerlab "$POKERLAB" --workers 1 2 4 \
  --out "$OUT/poker_tables_kaggle.json" 2>&1 | tee "$OUT/tables.log"

# 2. torch CUDA, both T4s in parallel (chess on 0, poker on 1)
if [ "${NG:-1}" -ge 2 ]; then PG=1; else PG=0; echo "WARNING: one GPU only; both families share GPU 0"; fi
CUDA_VISIBLE_DEVICES=0 python3 "$GPULAB/run_bench.py" --device cuda --only chess "${COMMON[@]}" \
  --out "$OUT/gpu_t4_chess.json" > "$OUT/gpu_chess.log" 2>&1 & C=$!
CUDA_VISIBLE_DEVICES=$PG python3 "$GPULAB/run_bench.py" --device cuda --only poker "${COMMON[@]}" \
  --out "$OUT/gpu_t4_poker.json" > "$OUT/gpu_poker.log" 2>&1 & P=$!
wait $C || echo "torch chess exit $?"; wait $P || echo "torch poker exit $?"
tail -n 20 "$OUT/gpu_chess.log" "$OUT/gpu_poker.log"

# 3. no-CUDA kernel on both T4s (real-search set on 0, edge set on 1)
mkdir -p "$OUT/in"
python3 "$GPULAB/pascal/gnue.py" --chesslab "$CHESSLAB" --net "$NET" --out "$OUT/in/real.gnue" \
  --expect-sha "$(python3 -c "import json;print(json.load(open('$GPULAB/results/sets/sets.json'))['real']['gnue_sha256'])")"
python3 "$GPULAB/pascal/gnue.py" --chesslab "$CHESSLAB" --net "$NET" --edge --out "$OUT/in/edge.gnue" \
  --expect-sha "$(python3 -c "import json;print(json.load(open('$GPULAB/results/sets/sets.json'))['edge']['gnue_sha256'])")"
for f in real_inputs real_expected edge_inputs edge_expected; do xz -dc "$GPULAB/results/sets/$f.bin.xz" > "$OUT/in/$f.bin"; done
gcc -O2 -Wall -Wno-unused-function -I"$NVT" -I"$NVT/../pascal" -DNVP_HEADER='"nvt.h"' -o "$OUT/nnue_t4" "$GPULAB/pascal/nnue_pascal.c"
B="1 8 32 128 512 2048 8192 32768 65536"
NVP_GPU=0 NVP_WAIT_US=0 timeout 600 "$OUT/nnue_t4" "$OUT/in/real.gnue" "$OUT/in/real_inputs.bin" "$OUT/in/real_expected.bin" \
  "$GPULAB/pascal/nnue_kernels_sm75.cubin" $B > "$OUT/nnue_t4_real.json" & R=$!
NVP_GPU=$PG NVP_WAIT_US=0 timeout 600 "$OUT/nnue_t4" "$OUT/in/edge.gnue" "$OUT/in/edge_inputs.bin" "$OUT/in/edge_expected.bin" \
  "$GPULAB/pascal/nnue_kernels_sm75.cubin" $B > "$OUT/nnue_t4_edge.json" & E=$!
wait $R || echo "nnue_t4 real exit $?"; wait $E || echo "nnue_t4 edge exit $?"
cat "$OUT/nnue_t4_real.json" "$OUT/nnue_t4_edge.json"

# merge the two torch GPU files into one result for compare.py
python3 - "$OUT" <<'EOF'
import json, sys
o = sys.argv[1]
parts = [json.load(open(f"{o}/{n}.json")) for n in ("gpu_t4_chess", "gpu_t4_poker") if __import__("os").path.exists(f"{o}/{n}.json")]
if parts:
    m = dict(parts[0]); m["runs"] = [r for p in parts for r in p["runs"]]
    json.dump(m, open(f"{o}/gpu_t4_torch.json", "w"), indent=1)
EOF
python3 "$GPULAB/compare.py" --cpu "$OUT/cpu_kaggle.json" --gpu "$OUT/gpu_t4_torch.json" \
  --pascal-label "Tesla T4" --pascal "$OUT/nnue_t4_real.json" --pascal-edge "$OUT/nnue_t4_edge.json" \
  --search "$GPULAB/results/search_probe_cloudcpu.json" --tables "$OUT/poker_tables_kaggle.json" \
  --md "$OUT/REPORT.md" | tee "$OUT/gates.txt"
echo "done: $OUT/REPORT.md"
