#!/bin/bash
# Kaggle T4 x2 part of the paired benchmark (user go 2026-12-19 22:24Z: "include it in the next bundle";
# standing rule: always use both T4s). ~40-50 min, needs Kaggle internet (pip, npm).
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

# 4. packed feature-transformer rows (chess E1 R1 deployment layout), plain vs packed kernel on the same GPU;
#    variants alternate between the two T4s
PK_JSON=$GPULAB/results/sets/packed_sets.json; PB="512 2048 8192 32768"; i=0; PIDS=""
if [ -f "$CHESSLAB/nnuec/deploy.py" ]; then
  for v in pk-h15 pk-h1 pk-c4; do
    GS=$(python3 -c "import json;print(json.load(open('$PK_JSON'))['$v']['gnue_sha256'])")
    PS=$(python3 -c "import json;print(json.load(open('$PK_JSON'))['$v']['gpk_sha256'])")
    python3 "$GPULAB/pascal/gpk.py" --chesslab "$CHESSLAB" --net "$NET" --variant $v --out "$OUT/in" --expect-sha "$PS" --expect-gnue-sha "$GS"
    for f in inputs expected; do xz -dc "$GPULAB/results/sets/${v}_$f.bin.xz" > "$OUT/in/${v}_$f.bin"; done
    G=$(( i % 2 )); [ "$PG" = 0 ] && G=0; i=$((i + 1))
    ( for mode in plain packed; do PKF=""; [ $mode = packed ] && PKF="$OUT/in/$v.gpk"
        NNUE_PACKED="$PKF" NVP_GPU=$G NVP_WAIT_US=0 timeout 300 "$OUT/nnue_t4" "$OUT/in/$v.gnue" "$OUT/in/${v}_inputs.bin" \
          "$OUT/in/${v}_expected.bin" "$GPULAB/pascal/nnue_kernels_sm75.cubin" $PB > "$OUT/nnue_t4_${v}_$mode.json" \
          || echo "nnue_t4 $v $mode exit $?"; done ) &
    PIDS="$PIDS $!"
    [ $G = 1 ] || [ "$PG" = 0 ] && { wait $PIDS; PIDS=""; }
  done
  if [ -n "$PIDS" ]; then wait $PIDS || true; fi
else echo "packed-row runs skipped: chess lab has no nnuec/deploy.py"; fi

# 5. self-play (R3): N concurrent games, every step evaluates all children of every game in one batch.
#    CPU baseline on this host first (1 and 4 threads), then GPU 0 alone (cohorts 1 and 2), then both T4s
#    at once (1024 games each, 2 move-generation threads each). record_hash must equal the CPU's (Gate A).
gcc -O3 -march=native -pthread -o "$OUT/sp_cpu" "$GPULAB/pascal/selfplay.c" -lm
gcc -O3 -march=native -pthread -I"$NVT" -I"$NVT/../pascal" -DSP_GPU -DNVP_HEADER='"nvt.h"' -o "$OUT/sp_t4" "$GPULAB/pascal/selfplay.c" -lm
SPG="1 4 16 64 256 1024"; NC=$(nproc)
"$OUT/sp_cpu" "$OUT/in/real.gnue" --check "$OUT/in/real_inputs.bin" "$OUT/in/real_expected.bin" | tee "$OUT/sp_cpu_check.json" || echo "sp_cpu check FAILED"
: > "$OUT/selfplay_cpu_kaggle.jsonl"
for t in 1 $NC; do THREADS=$t STEPS=200 "$OUT/sp_cpu" "$OUT/in/real.gnue" -- $SPG >> "$OUT/selfplay_cpu_kaggle.jsonl"; done
: > "$OUT/selfplay_t4_g0.jsonl"
for c in 1 2; do COHORTS=$c GEN_THREADS=$NC SP_VERIFY=8 STEPS=200 NVP_GPU=0 NVP_WAIT_US=0 timeout 600 \
  "$OUT/sp_t4" "$OUT/in/real.gnue" "$GPULAB/pascal/nnue_kernels_sm75.cubin" -- $SPG >> "$OUT/selfplay_t4_g0.jsonl" || echo "sp_t4 cohorts $c exit $?"; done
H=$(( NC / 2 )); [ $H -ge 1 ] || H=1
for g in $(echo 0 $PG | tr ' ' '\n' | sort -u); do COHORTS=2 GEN_THREADS=$H SP_VERIFY=8 STEPS=200 NVP_GPU=$g NVP_WAIT_US=0 timeout 600 \
  "$OUT/sp_t4" "$OUT/in/real.gnue" "$GPULAB/pascal/nnue_kernels_sm75.cubin" -- 1024 > "$OUT/selfplay_t4_both_g$g.jsonl" & SPP="${SPP:-} $!"; done
wait $SPP || true          # not a bare wait: the nvidia-smi monitor runs in the background too
python3 "$GPULAB/selfplay_compare.py" --cpu "$OUT/selfplay_cpu_kaggle.jsonl" --label "Tesla T4" \
  --gpu "$OUT/selfplay_t4_g0.jsonl" --gpu "$OUT/selfplay_t4_both_g0.jsonl" --gpu "$OUT/selfplay_t4_both_g$PG.jsonl" \
  --md "$OUT/SELFPLAY.md" 2> "$OUT/selfplay_gates.json" || true
python3 - "$OUT" "$PG" <<'EOF2'
import json, sys
o = sys.argv[1]; tot = 0
for g in sorted({"0", sys.argv[2]}):
    try: tot += json.loads(open(f"{o}/selfplay_t4_both_g{g}.jsonl").readline())["positions_per_s"]
    except Exception: pass
with open(f"{o}/SELFPLAY.md", "a") as f:
    f.write(f"\nAll T4s at once, 1024 games each: aggregate {tot:,.0f} positions/s (compare with the best CPU row for 1024 games above)\n"
            if tot else "\nAll T4s at once: NOT RUN (no result)\n")
EOF2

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
  --packed "$OUT"/nnue_t4_pk-*.json --md "$OUT/REPORT.md" | tee "$OUT/gates.txt"
cat "$OUT/SELFPLAY.md" >> "$OUT/REPORT.md" 2>/dev/null || true
echo "done: $OUT/REPORT.md"
