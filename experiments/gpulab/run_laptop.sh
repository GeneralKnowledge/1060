#!/bin/bash
# GTX 1060 run of the paired benchmark. NOT RUN YET: needs the user's explicit go and a thermal check.
# GPU time ~2-3 min; CPU light (export ~20 s, no Stockfish build, no CPU sweeps unless CPU=1).
#
#   LLMASM=~/1060-table/experiments/llmasm CHESSLAB=<chess lab chesslab dir> NET=<nn-37f18f62d772.nnue> \
#   POKERLAB=<poker lab root> ./run_laptop.sh
# Options: TORCH=1 also runs the conventional CUDA path (only if torch <= 2.14 with CUDA sees the GPU);
#          CPU=1 also measures the laptop's own CPU baselines (sustained 4-core load ~4 min: ask first).
#          MAX_GPU_C (default 70) / MAX_CPU_C (default 80): refuse to start above these temperatures.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${LLMASM:?engine checkout experiments/llmasm (gkdu7e line, for pascal/nvp.h + bonsai/gpu_wait.sh)}"
: "${CHESSLAB:?}"; : "${NET:?}"; : "${POKERLAB:?}"
OUT="$HERE/runs/laptop-$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
temps() { nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu --format=csv,noheader 2>/dev/null
          (sensors 2>/dev/null | grep -E 'Package id 0|Tctl' | head -1) || true; }

# ---- thermal check (pain point: laptop thermal history) ----
G=$(nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1)
C=$(sensors 2>/dev/null | awk '/Package id 0/{gsub(/[+°C]/,"",$4); print int($4); exit}')
log "start temps: GPU ${G} C, CPU ${C:-?} C"; temps | tee -a "$OUT/run.log"
[ "$G" -le "${MAX_GPU_C:-70}" ] || { log "GPU ${G} C > ${MAX_GPU_C:-70} C: not starting"; exit 1; }
[ -z "${C:-}" ] || [ "$C" -le "${MAX_CPU_C:-80}" ] || { log "CPU ${C} C > ${MAX_CPU_C:-80} C: not starting"; exit 1; }
. "$LLMASM/bonsai/gpu_wait.sh"; gpu_wait

# ---- inputs: real-search positions + Stockfish's own outputs (committed dump), net in the kernel layout ----
python3 "$HERE/pascal/export_nnue.py" --chesslab "$CHESSLAB" --net "$NET" \
  --search-dump "$HERE/results/search_evals_bench_d13.tsv.xz" --out "$OUT/gnue" | tee -a "$OUT/run.log"
gcc -O2 -Wall -Wno-unused-function -I"$LLMASM/pascal" -o "$OUT/nnue_pascal" "$HERE/pascal/nnue_pascal.c"
sha256sum "$HERE/pascal/nnue_kernels.cubin" | tee -a "$OUT/run.log"

# ---- no-CUDA kernel on the Bonsai driver layer: correctness on all positions, dispatch, bandwidth, batches ----
START=$(date +%s)
log "no-CUDA NNUE kernel"
NVP_WAIT_US=0 timeout 600 "$OUT/nnue_pascal" "$OUT/gnue/weights.gnue" "$OUT/gnue/inputs.bin" "$OUT/gnue/expected.bin" \
  "$HERE/pascal/nnue_kernels.cubin" 1 8 32 128 512 2048 8192 32768 > "$OUT/nnue_pascal.json" || log "nnue_pascal exit $?"
cat "$OUT/nnue_pascal.json" | tee -a "$OUT/run.log"
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | tee -a "$OUT/run.log" || true
temps | tee -a "$OUT/run.log"

# ---- optional: conventional CUDA (torch) on the same GPU ----
GPU_ARGS=()
if [ -n "${TORCH:-}" ] && python3 -c 'import torch,sys; v=tuple(map(int,torch.__version__.split("+")[0].split(".")[:2])); sys.exit(0 if torch.cuda.is_available() and v<=(2,14) else 1)'; then
  log "torch CUDA path"
  timeout 1200 python3 "$HERE/run_bench.py" --device cuda --chesslab "$CHESSLAB" --net "$NET" --pokerlab "$POKERLAB" \
    --search-dump "$HERE/results/search_evals_bench_d13.tsv.xz" --wide-l1 512 --wide-hidden 512 --hands 300000 \
    --out "$OUT/gpu_1060_torch.json" 2>&1 | tee -a "$OUT/run.log"
  GPU_ARGS=(--gpu "$OUT/gpu_1060_torch.json")
  temps | tee -a "$OUT/run.log"
fi
CPU_FILE="$HERE/results/cpu_cloud4.json"
if [ -n "${CPU:-}" ]; then
  log "laptop CPU baselines (same host)"
  python3 "$HERE/run_bench.py" --device cpu --chesslab "$CHESSLAB" --net "$NET" --pokerlab "$POKERLAB" \
    --search-dump "$HERE/results/search_evals_bench_d13.tsv.xz" --wide-l1 512 --wide-hidden 512 --hands 300000 \
    --out "$OUT/cpu_laptop.json" 2>&1 | tee -a "$OUT/run.log"
  CPU_FILE="$OUT/cpu_laptop.json"
fi
python3 "$HERE/compare.py" --cpu "$CPU_FILE" "${GPU_ARGS[@]}" --pascal "$OUT/nnue_pascal.json" \
  --search "$HERE/results/search_probe_cloudcpu.json" --tables "$HERE/results/poker_tables_cloudcpu.json" \
  --md "$OUT/REPORT.md" | tee -a "$OUT/run.log"
log "done: $OUT/REPORT.md"
