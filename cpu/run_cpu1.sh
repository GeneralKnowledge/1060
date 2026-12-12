#!/usr/bin/env bash
# CPU track, experiment 1: Ternary-Bonsai-1.7B on the CPU only (no GPU), our AVX2 engine (ternc) vs stock
# llama.cpp and the PrismML fork, on identical weights (lossless conversions). ~30-40 min, one run.
#
#   cd ~/1060-cpu/cpu && ./run_cpu1.sh            (THREADS=6 N_GSM=20 N_CODE=10 ROUNDS=3 by default)
#
# Phases: 0 hardware + temps logger, 1 model download (442 MB, once) + lossless conversions, 2 CPU-only builds of
# llama.cpp upstream and the Prism fork (pinned commits, -j4, once), 3 ternc build + kernel exactness check +
# memory bandwidth + kernel GB/s, 4 speed (pp128/tg64, engines interleaved, ROUNDS rounds) + thread sweep,
# 5 load time + peak RSS, 6 quality (GSM8K first N_GSM + N_CODE code tasks, greedy, thinking off) with token
# identity vs the fork.  Never touches the GPU (CUDA_VISIBLE_DEVICES= , CPU-only builds).  Between phases it waits
# (COOL_MAX_S, default 2 min) for the CPU to cool below COOL_C (70 C); SKIP_QUALITY=1 skips phase 6; temperatures go to temps.csv, maxima per phase to SUMMARY.md.
# Results: ~/cpu-track/runs/cpu1-<time>/SUMMARY.md
set -uo pipefail
export CUDA_VISIBLE_DEVICES=
HERE=$(cd "$(dirname "$0")" && pwd)
THREADS=${THREADS:-6}; N_GSM=${N_GSM:-20}; N_CODE=${N_CODE:-10}; ROUNDS=${ROUNDS:-3}
COOL_C=${COOL_C:-70}; COOL_MAX_S=${COOL_MAX_S:-120}; SKIP_QUALITY=${SKIP_QUALITY:-0}
BASE=${CPU_TRACK_DIR:-$HOME/cpu-track}
MODELS=${MODELS:-$HOME/1060/models}
OUT=$BASE/runs/cpu1-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p "$OUT" "$MODELS" "$BASE"
exec > >(tee "$OUT/log.txt") 2>&1
echo "run $OUT  threads $THREADS  git $(git -C "$HERE" rev-parse --short HEAD)"

# ---- temperatures: max over thermal zones + coretemp, mean core MHz, every 2 s ----
PHASE_FILE=$OUT/.phase; echo setup > "$PHASE_FILE"
temp_now() {
  local m=0 v
  for f in /sys/class/thermal/thermal_zone*/temp /sys/class/hwmon/hwmon*/temp*_input; do
    [ -r "$f" ] || continue; v=$(cat "$f" 2>/dev/null) || continue
    [ "${v:-0}" -gt "$m" ] 2>/dev/null && m=$v
  done
  echo $((m / 1000))
}
( while true; do
    mhz=$(awk '/cpu MHz/ {s+=$4; n++} END {if (n) printf "%.0f", s/n}' /proc/cpuinfo)
    echo "$(date +%s),$(cat "$PHASE_FILE"),$(temp_now),$mhz"; sleep 2
  done > "$OUT/temps.csv" ) &
TEMPS_PID=$!
trap 'kill $TEMPS_PID 2>/dev/null' EXIT
phase() { echo "$1" > "$PHASE_FILE"; echo; echo "== $1  ($(date -u +%H:%M:%SZ), $(temp_now) C)"; }
cooldown() {
  local i=0
  while [ "$(temp_now)" -ge "$COOL_C" ] && [ $i -lt $((COOL_MAX_S / 2)) ]; do sleep 2; i=$((i + 1)); done
  [ $i -gt 0 ] && echo "   (cooled $((i * 2)) s to $(temp_now) C)"
  return 0
}

phase hardware
{ lscpu | grep -E "Model name|^CPU\(s\)|Thread|Core|MHz|L2|L3|Flags" | sed 's/Flags:.*\(avx2\).*/Flags: ... avx2 .../'
  free -m; uname -r
  cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null
  cat /sys/class/power_supply/AC*/online 2>/dev/null | sed 's/^/AC online: /'
  grep -q avx512f /proc/cpuinfo && echo "AVX-512: yes" || echo "AVX-512: no"
  grep -q avx_vnni /proc/cpuinfo && echo "AVX-VNNI: yes" || echo "AVX-VNNI: no"; } | tee "$OUT/hw.txt"

phase model
PQ2=$MODELS/Ternary-Bonsai-1.7B-PQ2_0.gguf
if [ "$(stat -c %s "$PQ2" 2>/dev/null)" != 463290464 ]; then
  curl -fL --retry 3 -o "$PQ2.part" https://huggingface.co/prism-ml/Ternary-Bonsai-1.7B-gguf/resolve/main/Ternary-Bonsai-1.7B-PQ2_0.gguf \
    && mv "$PQ2.part" "$PQ2" || { echo "FAIL: download"; exit 1; }
fi
sha256sum "$PQ2" | tee -a "$OUT/hw.txt"
PTQ1=$MODELS/Ternary-Bonsai-1.7B-PTQ1_0-lossless.gguf; Q2G64=$MODELS/Ternary-Bonsai-1.7B-Q2_0g64-lossless.gguf
[ -s "$PTQ1" ] || python3 "$HERE/tools/pq2_convert.py" ptq1 "$PQ2" "$PTQ1" || { echo "FAIL: ptq1 convert"; exit 1; }
[ -s "$Q2G64" ] || python3 "$HERE/tools/pq2_convert.py" q2_0 "$PQ2" "$Q2G64" || { echo "FAIL: q2_0 convert"; exit 1; }

phase builds
build() {  # name repo sha
  local d=$BASE/llama-$1
  if [ ! -x "$d/build/bin/llama-server" ] || [ "$(cat "$d/.sha" 2>/dev/null)" != "$3" ]; then
    rm -rf "$d"; mkdir -p "$d"
    ( cd "$d" && git init -q && git fetch -q --depth 1 "$2" "$3" && git checkout -q FETCH_HEAD ) || return 1
    cmake -S "$d" -B "$d/build" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
      -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_TESTS=OFF > "$OUT/build-$1.log" 2>&1 || return 1
    nice -n 10 cmake --build "$d/build" -j4 --target llama-bench llama-server >> "$OUT/build-$1.log" 2>&1 || return 1
    echo "$3" > "$d/.sha"
  fi
  echo "   $1 at $3 ready"
}
# pinned (full SHAs: git fetch by SHA needs the full id). upstream master 2026-12-12, prism branch 2026-12-09
UP_FULL=${UP_FULL:-0528f5a21c8410eeccc66fa0b998c06f1f02d169}; PRISM_FULL=${PRISM_FULL:-cefef7c9d1415814ef2d00ca721ee1b8a6984d55}
build up https://github.com/ggml-org/llama.cpp "$UP_FULL" || { echo "FAIL: build upstream (see build-up.log)"; exit 1; }
build prism https://github.com/PrismML-Eng/llama.cpp "$PRISM_FULL" || { echo "FAIL: build prism (see build-prism.log)"; exit 1; }
UPB=$BASE/llama-up/build/bin; PRB=$BASE/llama-prism/build/bin
cooldown

phase kernels
make -s -C "$HERE/engine" clean all || { echo "FAIL: ternc build"; exit 1; }
TERNC=$HERE/engine/ternc
"$HERE/engine/kbench" check | tail -1 | tee "$OUT/kcheck.txt"
grep -q "CHECK PASS" "$OUT/kcheck.txt" || { echo "FAIL: kernel exactness"; exit 1; }
"$HERE/engine/kbench" bw 12 | tee "$OUT/bw.txt"
cooldown
"$HERE/engine/kbench" mv "$THREADS" | tee "$OUT/mv.txt"
cooldown

phase speed
# engine name -> command printing one line we parse (pp tok/s, tg tok/s)
run_engine() {
  case $1 in
    up_q2)     "$UPB/llama-bench" -m "$Q2G64" -t "$2" -p "$3" -n "$4" -r 1 -o csv 2>/dev/null ;;
    fork_pq2)  "$PRB/llama-bench" -m "$PQ2"   -t "$2" -p "$3" -n "$4" -r 1 -o csv 2>/dev/null ;;
    fork_ptq1) "$PRB/llama-bench" -m "$PTQ1"  -t "$2" -p "$3" -n "$4" -r 1 -o csv 2>/dev/null ;;
    ternc_q2t) "$TERNC" bench "$PQ2" --fmt q2t --threads "$2" --pp "$3" --tg "$4" --reps 1 2>/dev/null ;;
    ternc_t1)  "$TERNC" bench "$PQ2" --fmt t1  --threads "$2" --pp "$3" --tg "$4" --reps 1 2>/dev/null ;;
  esac
}
ENGINES=(up_q2 fork_pq2 fork_ptq1 ternc_q2t ternc_t1)
echo -e "round\tengine\tthreads\tpp\ttg\ttemp_start\ttemp_end" > "$OUT/speed.tsv"
for r in $(seq 1 "$ROUNDS"); do
  n=${#ENGINES[@]}
  for k in $(seq 0 $((n - 1))); do
    e=${ENGINES[$(((k + r - 1) % n))]}   # rotate the order every round (clock/thermal drift)
    cooldown; t0=$(temp_now)
    o=$(run_engine "$e" "$THREADS" 128 64)
    read -r pp tg < <(python3 "$HERE/tools/parse_bench.py" <<< "$o")
    echo -e "$r\t$e\t$THREADS\t$pp\t$tg\t$t0\t$(temp_now)" | tee -a "$OUT/speed.tsv"
  done
done
echo -e "engine\tthreads\ttg32" > "$OUT/sweep.tsv"
for e in fork_pq2 ternc_q2t ternc_t1; do
  for t in 1 3 6 12; do
    cooldown
    o=$(run_engine "$e" "$t" 0 32)
    read -r pp tg < <(python3 "$HERE/tools/parse_bench.py" <<< "$o")
    echo -e "$e\t$t\t$tg" | tee -a "$OUT/sweep.tsv"
  done
done

phase load
# wall time + peak RSS of: load the model and produce 1 token (page cache warm: each runs twice, second counts)
echo -e "engine\twall_s\tpeak_rss_mib" > "$OUT/load.tsv"
for e in up_q2 fork_pq2 fork_ptq1 ternc_q2t ternc_t1; do
  for i in 1 2; do
    o=$(python3 "$HERE/tools/measure.py" bash -c "$(declare -f run_engine); UPB=$UPB PRB=$PRB Q2G64=$Q2G64 PQ2=$PQ2 PTQ1=$PTQ1 TERNC=$TERNC run_engine $e $THREADS 1 1 > /dev/null")
  done
  echo -e "$e\t$o" | tee -a "$OUT/load.tsv"
done
cooldown

phase quality
[ "$SKIP_QUALITY" = 1 ] && echo "   skipped (SKIP_QUALITY=1)"
[ "$SKIP_QUALITY" = 1 ] || {
DATA=$HERE/data
python3 "$HERE/tools/cpu_eval.py" --out "$OUT/eval" --data "$DATA" --ternc "$TERNC" --model-pq2 "$PQ2" \
  --threads "$THREADS" --n-gsm "$N_GSM" --n-code "$N_CODE" --max-tokens 512 \
  --engine "fork_pq2=server:$PRB/llama-server:$PQ2" --engine ternc_q2t=ternc:q2t --engine ternc_t1=ternc:t1 \
  --engine "up_q2=server:$UPB/llama-server:$Q2G64" --engine "fork_ptq1=server:$PRB/llama-server:$PTQ1" \
  || echo "FAIL: quality phase"
}

phase done
python3 "$HERE/tools/summarize.py" "$OUT" > "$OUT/SUMMARY.md"
cat "$OUT/SUMMARY.md"
