#!/bin/bash
# GTX 1060 run of the chess NNUE kernel (no-CUDA, Bonsai driver layer). User go 2026-12-19 22:24Z, with
# thermal interlocks. GPU time ~3-4 min. CPU work: unpack inputs + build two weight files (numpy, ~20 s),
# then only the host side of the GPU runs. No CPU benchmarks run here (the CPU baselines are the
# committed cloud measurements plus Stockfish's own ~4M evals/s).
#
#   LLMASM=<engine checkout>/experiments/llmasm CHESSLAB=<dir holding nnuec/> [NET=nn-37f18f62d772.nnue] ./run_laptop.sh
#
# Interlocks: refuses to start unless GPU < MAX_GPU_C (70) and CPU package < MAX_CPU_C (80) and the
# 1-minute load average < MAX_LOAD (2.0, i.e. nothing CPU-heavy alongside). A watchdog samples both
# temperatures every second during the run and kills the GPU job (run marked ABORTED) at either limit.
# Logged: nvidia-smi temperature / utilisation / clocks / power every 500 ms, CPU package temperature.
set -euo pipefail
shopt -s nullglob
HERE="$(cd "$(dirname "$0")" && pwd)"
: "${LLMASM:?engine checkout experiments/llmasm (gkdu7e line: pascal/nvp.h + bonsai/gpu_wait.sh)}"
: "${CHESSLAB:?directory containing the chess lab nnuec/ package (numpy only)}"
MAX_GPU_C=${MAX_GPU_C:-70}; MAX_CPU_C=${MAX_CPU_C:-80}; MAX_LOAD=${MAX_LOAD:-2.0}
OUT="$HERE/runs/laptop-$(date -u +%Y%m%dT%H%M%SZ)"; mkdir -p "$OUT"
log() { echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
gpu_c() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader,nounits | head -1; }
cpu_c() {   # CPU package temperature, C: lm-sensors if installed, else coretemp/k10temp from /sys/class/hwmon
  local t=""
  if command -v sensors >/dev/null 2>&1; then
    t=$(sensors 2>/dev/null | awk '/Package id 0|Tctl/{gsub(/[^0-9.]/,"",$4); if ($4 == "") next; print int($4); exit}' || true)
  fi
  if [ -z "$t" ]; then
    for h in /sys/class/hwmon/hwmon*; do
      case "$(cat "$h/name" 2>/dev/null)" in coretemp|k10temp)
        [ -r "$h/temp1_input" ] && t=$(( $(cat "$h/temp1_input") / 1000 )) && break;; esac
    done
  fi
  echo "$t"
}

# ---- provenance: exact code this run used (git archive fills COMMIT via export-subst) ----
{ echo "gpulab_commit: $(cat "$HERE/COMMIT" 2>/dev/null)"
  git -C "$HERE" rev-parse HEAD 2>/dev/null | sed 's/^/gpulab_git_head: /' || true
  echo "nvp_h_sha256: $(sha256sum "$LLMASM/pascal/nvp.h" | cut -d' ' -f1)"
  echo "sf18_py_sha256: $(sha256sum "$CHESSLAB/nnuec/sf18.py" | cut -d' ' -f1)"
  echo "cubin_sha256: $(sha256sum "$HERE/pascal/nnue_kernels.cubin" | cut -d' ' -f1)"
  echo "host: $(hostname) $(uname -r); driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
} > "$OUT/PROVENANCE"
cat "$OUT/PROVENANCE" >> "$OUT/run.log"

# ---- preflight interlocks ----
G=$(gpu_c); C=$(cpu_c); L=$(cut -d' ' -f1 /proc/loadavg)
log "preflight: GPU ${G} C (limit <${MAX_GPU_C}), CPU ${C:-?} C (limit <${MAX_CPU_C}), load ${L} (limit <${MAX_LOAD})"
ps -eo pcpu,comm --sort=-pcpu | head -6 >> "$OUT/run.log"
[ -n "$C" ] || { log "no CPU temperature (sensors or /sys/class/hwmon coretemp): not starting (interlock needs it)"; echo REFUSED > "$OUT/STATUS"; exit 1; }
[ "$G" -lt "$MAX_GPU_C" ] || { log "GPU too hot: not starting"; echo REFUSED > "$OUT/STATUS"; exit 1; }
[ "$C" -lt "$MAX_CPU_C" ] || { log "CPU too hot: not starting"; echo REFUSED > "$OUT/STATUS"; exit 1; }
awk -v l="$L" -v m="$MAX_LOAD" 'BEGIN{exit !(l < m)}' || { log "load ${L}: something CPU-heavy is running; not starting"; echo REFUSED > "$OUT/STATUS"; exit 1; }
. "$LLMASM/bonsai/gpu_wait.sh"; gpu_wait

# ---- inputs: committed position sets (features + Stockfish's own outputs); weights from the net ----
if [ -z "${NET:-}" ]; then
  for c in ~/chesslab-work/nets ~/gpulab-work/nets ~/1060-chess/experiments/chesslab/nets ~/nets; do
    [ -f "$c/nn-37f18f62d772.nnue" ] && NET="$c/nn-37f18f62d772.nnue" && break
  done
fi
if [ -z "${NET:-}" ]; then
  NET="$OUT/nn-37f18f62d772.nnue"
  curl -fsSL -o "$NET" https://tests.stockfishchess.org/api/nn/nn-37f18f62d772.nnue || { log "net download failed; pass NET="; exit 1; }
fi
echo "37f18f62d772f3107e1d6aaca3898c130c3c86f2ab63e6555fbbca20635a899d  $NET" | sha256sum -c --quiet || { log "net sha256 mismatch"; exit 1; }
SETS="$HERE/results/sets"
SHA_REAL=$(python3 -c "import json;print(json.load(open('$SETS/sets.json'))['real']['gnue_sha256'])")
SHA_EDGE=$(python3 -c "import json;print(json.load(open('$SETS/sets.json'))['edge']['gnue_sha256'])")
mkdir -p "$OUT/in"
python3 "$HERE/pascal/gnue.py" --chesslab "$CHESSLAB" --net "$NET" --out "$OUT/in/real.gnue" --expect-sha "$SHA_REAL" | tee -a "$OUT/run.log"
python3 "$HERE/pascal/gnue.py" --chesslab "$CHESSLAB" --net "$NET" --edge --out "$OUT/in/edge.gnue" --expect-sha "$SHA_EDGE" | tee -a "$OUT/run.log"
for f in real_inputs real_expected edge_inputs edge_expected; do xz -dc "$SETS/$f.bin.xz" > "$OUT/in/$f.bin"; done
gcc -O2 -Wall -Wno-unused-function -I"$LLMASM/pascal" -o "$OUT/nnue_pascal" "$HERE/pascal/nnue_pascal.c"
sha256sum "$HERE/pascal/nnue_kernels.cubin" | tee -a "$OUT/run.log"

# ---- monitor + thermal watchdog ----
nvidia-smi --query-gpu=timestamp,temperature.gpu,utilization.gpu,utilization.memory,clocks.sm,clocks.mem,power.draw \
  --format=csv,noheader -lms 500 > "$OUT/gpu_monitor.csv" 2>/dev/null & MON=$!
JOB_PID_FILE="$OUT/job.pid"
watchdog() {
  while :; do
    local g c; g=$(gpu_c); c=$(cpu_c)
    echo "$(date -u +%H:%M:%S) $g $c" >> "$OUT/temps.log"
    if [ "${g:-0}" -ge "$MAX_GPU_C" ] || [ "${c:-0}" -ge "$MAX_CPU_C" ]; then
      echo "ABORTED: GPU ${g} C / CPU ${c} C reached a limit (${MAX_GPU_C}/${MAX_CPU_C})" > "$OUT/STATUS"
      [ -f "$JOB_PID_FILE" ] && kill "$(cat "$JOB_PID_FILE")" 2>/dev/null
      return
    fi
    sleep 1
  done
}
watchdog & WD=$!
cleanup() { kill $WD $MON 2>/dev/null || true; }
trap cleanup EXIT

START=$(date +%s); RC=0
BATCHES="1 8 32 128 512 2048 8192 32768 65536"
SETS_RUN="real edge"; [ -n "${SELFPLAY_ONLY:-}" ] && SETS_RUN=""   # SELFPLAY_ONLY=1: self-play part only
for set in $SETS_RUN; do
  [ -f "$OUT/STATUS" ] && break
  log "no-CUDA NNUE kernel, $set set (batches $BATCHES)"
  NVP_WAIT_US=0 timeout 600 "$OUT/nnue_pascal" "$OUT/in/$set.gnue" "$OUT/in/${set}_inputs.bin" "$OUT/in/${set}_expected.bin" \
    "$HERE/pascal/nnue_kernels.cubin" $BATCHES > "$OUT/nnue_pascal_$set.json" & echo $! > "$JOB_PID_FILE"
  wait "$(cat "$JOB_PID_FILE")" || { RC=$?; log "nnue_pascal ($set) exit $RC"; }
  rm -f "$JOB_PID_FILE"
  cat "$OUT/nnue_pascal_$set.json" >> "$OUT/run.log"
done
# packed feature-transformer rows (chess E1 R1 layout): each variant through the plain kernel (its
# dequantised weights) and through k_nnue_eval_pk (packed rows); same inputs, same expected outputs
PK_JSON="$SETS/packed_sets.json"
if [ -z "${SELFPLAY_ONLY:-}" ] && [ -f "$PK_JSON" ] && [ -f "$CHESSLAB/nnuec/deploy.py" ]; then
  PB="512 2048 8192 32768"
  for v in pk-h15 pk-h1 pk-c4; do
    [ -f "$OUT/STATUS" ] && break
    GS=$(python3 -c "import json;print(json.load(open('$PK_JSON'))['$v']['gnue_sha256'])")
    PS=$(python3 -c "import json;print(json.load(open('$PK_JSON'))['$v']['gpk_sha256'])")
    python3 "$HERE/pascal/gpk.py" --chesslab "$CHESSLAB" --net "$NET" --variant $v --out "$OUT/in" \
      --expect-sha "$PS" --expect-gnue-sha "$GS" | tee -a "$OUT/run.log"
    for f in inputs expected; do xz -dc "$SETS/${v}_$f.bin.xz" > "$OUT/in/${v}_$f.bin"; done
    for mode in plain packed; do
      [ -f "$OUT/STATUS" ] && break
      log "no-CUDA NNUE kernel, $v ($mode)"
      PKF=""; [ $mode = packed ] && PKF="$OUT/in/$v.gpk"
      NNUE_PACKED="$PKF" NVP_WAIT_US=0 timeout 300 "$OUT/nnue_pascal" "$OUT/in/$v.gnue" "$OUT/in/${v}_inputs.bin" \
        "$OUT/in/${v}_expected.bin" "$HERE/pascal/nnue_kernels.cubin" $PB > "$OUT/nnue_pascal_${v}_$mode.json" & echo $! > "$JOB_PID_FILE"
      wait "$(cat "$JOB_PID_FILE")" || { RC=$?; log "nnue_pascal ($v $mode) exit $RC"; }
      rm -f "$JOB_PID_FILE"
    done
  done
else
  log "packed-row runs skipped (no packed_sets.json or chess lab without nnuec/deploy.py)"
fi
# self-play (R3): CPU baseline on this laptop first (short: ~10 s per thread count, nothing else running),
# then the GPU, cohorts 1 and 2, with in-run CPU re-checks; record_hash must equal the CPU's (Gate A)
if [ ! -f "$OUT/STATUS" ]; then
  gcc -O3 -march=native -pthread -o "$OUT/sp_cpu" "$HERE/pascal/selfplay.c" -lm
  gcc -O3 -march=native -pthread -I"$LLMASM/pascal" -DSP_GPU -o "$OUT/sp_gpu" "$HERE/pascal/selfplay.c" -lm
  SPG="1 4 16 64 256 1024"; NC=$(nproc); [ "$NC" -gt 4 ] && NC=4
  log "self-play CPU baseline (threads 1 and $NC)"
  : > "$OUT/selfplay_cpu_laptop.jsonl"
  for t in 1 $NC; do
    [ -f "$OUT/STATUS" ] && break
    THREADS=$t STEPS=200 timeout 300 "$OUT/sp_cpu" "$OUT/in/real.gnue" -- $SPG >> "$OUT/selfplay_cpu_laptop.jsonl" & echo $! > "$JOB_PID_FILE"
    wait "$(cat "$JOB_PID_FILE")" || { RC=$?; log "sp_cpu exit $RC"; }; rm -f "$JOB_PID_FILE"
  done
  : > "$OUT/selfplay_gpu.jsonl"
  for c in 1 2; do
    [ -f "$OUT/STATUS" ] && break
    log "self-play GPU, cohorts $c"
    COHORTS=$c GEN_THREADS=$NC SP_VERIFY=8 STEPS=200 NVP_WAIT_US=0 timeout 600 "$OUT/sp_gpu" "$OUT/in/real.gnue" \
      "$HERE/pascal/nnue_kernels.cubin" -- $SPG >> "$OUT/selfplay_gpu.jsonl" & echo $! > "$JOB_PID_FILE"
    wait "$(cat "$JOB_PID_FILE")" || { RC=$?; log "sp_gpu exit $RC"; }; rm -f "$JOB_PID_FILE"
  done
fi
cleanup
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | tee -a "$OUT/run.log" || true
[ -f "$OUT/STATUS" ] || echo "FINISHED rc=$RC (non-zero = kernel error or output mismatches)" > "$OUT/STATUS"
log "status: $(cat "$OUT/STATUS"); peak temps (GPU, CPU): $(awk '{if($2>g)g=$2; if($3>c)c=$3} END{print g, c}' "$OUT/temps.log")"

python3 "$HERE/compare.py" --cpu "$HERE/results/cpu_cloud4.json" --pascal "$OUT/nnue_pascal_real.json" \
  --pascal-edge "$OUT/nnue_pascal_edge.json" --monitor "$OUT/gpu_monitor.csv" --status "$OUT/STATUS" \
  --packed "$OUT"/nnue_pascal_pk-*.json \
  --search "$HERE/results/search_probe_cloudcpu.json" --tables "$HERE/results/poker_tables_cloudcpu.json" \
  --md "$OUT/REPORT.md" > "$OUT/compare.json" || true
python3 "$HERE/selfplay_compare.py" --cpu "$OUT/selfplay_cpu_laptop.jsonl" --label "GTX 1060" --gpu "$OUT/selfplay_gpu.jsonl" \
  --md "$OUT/SELFPLAY.md" 2> "$OUT/selfplay_gates.json" >/dev/null && cat "$OUT/SELFPLAY.md" >> "$OUT/REPORT.md" || true
{ echo; echo "## Provenance"; echo; sed 's/^/    /' "$OUT/PROVENANCE"; } >> "$OUT/REPORT.md"
cat "$OUT/REPORT.md"
log "done: $OUT (send REPORT.md, nnue_pascal_*.json, STATUS, temps.log tail)"
