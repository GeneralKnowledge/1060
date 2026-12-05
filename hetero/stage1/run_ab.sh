#!/bin/bash
# Interleaved A/B of engine configurations with medians (replaces run_opts.sh's best-of-runs pick).
# ROUNDS rounds; each round runs every configuration once, in alternating order (ABAB.., then BABA..),
# each as a fresh process: load, then prompt + 64 greedy tokens REPEAT times in-process. Per process
# the decode tok/s of runs 2..REPEAT are kept (run 1 is warm-up); the report gives the median over all
# kept runs, min/max, the median of per-round paired differences vs the first configuration, and
# whether every process produced the same 64 ids as the first configuration.
# CHECK=1 then dumps x after every layer for each configuration and compares with ONE fp32 NumPy
# reference (cached, OPENBLAS/OMP threads capped at 2 to keep the CPU load light).
#   MODEL=... (default 9B Q2_0)  ROUNDS=5  REPEAT=3
#   CONFIGS="label:ENV=.. ENV=..;label2:..." (default: pre-audit baseline vs current defaults)
# About 6-8 min with the defaults (+3-5 min of CPU for CHECK=1). GPU must be free (waits for it).
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
ENG="$REPO/experiments/llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
ROUNDS=${ROUNDS:-5}; REPEAT=${REPEAT:-3}
CONFIGS=${CONFIGS:-"base:BONSAI_PREP2=0 BONSAI_PB_VARIANT=;defaults:"}
OUT="$REPO/hetero/results/stage1/$(date -u +%Y%m%dT%H%M%SZ)-ab"; mkdir -p "$OUT"
FORCE=${FORCE:-}; . "$ENG/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_pascal" "$ENG/bonsai_pascal.c" -lm || exit 1
TOKS="760,6511,314,9338,369"
START=$(date +%s)
IFS=';' read -ra CFG <<< "$CONFIGS"
NC=${#CFG[@]}
echo "model $MODEL; $ROUNDS rounds x $NC configs x $REPEAT in-process runs; $(date -u +%H:%M:%SZ)" | tee "$OUT/ab.txt"
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader | sed 's/^/gpu before: /' | tee -a "$OUT/ab.txt"
: > "$OUT/ab.psv"
for r in $(seq 1 "$ROUNDS"); do
  order=$(seq 0 $((NC - 1))); [ $((r % 2)) = 0 ] && order=$(seq $((NC - 1)) -1 0)
  for i in $order; do
    label=${CFG[$i]%%:*}; envs=${CFG[$i]#*:}
    log="$OUT/r${r}_$label.log"
    env $envs BONSAI_REPEAT=$REPEAT timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$TOKS" 64 1024 > "$log" 2>&1
    rc=$?
    tps=$(grep -oP 'run ([2-9]|[1-9][0-9]): decode .*?\(\K[0-9.]+(?= tok/s)' "$log" | tr '\n' ' ')
    ids=$(grep 'generated:' "$log" | tail -1 | sed 's/.*generated: //')
    temp=$(nvidia-smi --query-gpu=temperature.gpu,clocks.sm --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    echo "$r|$label|$envs|$rc|$tps|$temp|$ids" >> "$OUT/ab.psv"
    printf 'round %s %-10s exit %s  tok/s %s  gpu temp,clk %s\n' "$r" "$label" "$rc" "$tps" "$temp" | tee -a "$OUT/ab.txt"
  done
done
python3 - "$OUT/ab.psv" <<'PY' | tee -a "$OUT/ab.txt" | tee "$OUT/ab.md"
import sys, statistics as st
rows = [l.rstrip("\n").split("|") for l in open(sys.argv[1]) if l.strip()]
labels = []
for r in rows:
    if r[1] not in labels: labels.append(r[1])
ref = labels[0]
ref_ids = next(r[6] for r in rows if r[1] == ref and r[3] == "0")
per = {l: [] for l in labels}; rmed = {}
for r in rows:
    v = [float(x) for x in r[4].split()]
    per[r[1]] += v
    if v: rmed[(r[0], r[1])] = st.median(v)
print(f"\n| config | env | runs | median tok/s | min | max | paired diff vs {ref} (median of rounds) | same ids every process |")
print("|---|---|---:|---:|---:|---:|---:|---|")
for l in labels:
    v = per[l]; env = next(r[2] for r in rows if r[1] == l)
    same = all(r[6] == ref_ids and r[3] == "0" for r in rows if r[1] == l)
    diffs = [rmed[(k, l)] / rmed[(k, ref)] - 1 for (k, ll) in rmed if ll == l and (k, ref) in rmed]
    d = f"{st.median(diffs):+.2%} (range {min(diffs):+.2%} .. {max(diffs):+.2%})" if diffs and l != ref else "-"
    if v:
        print(f"| {l} | `{env or '(defaults)'}` | {len(v)} | {st.median(v):.2f} | {min(v):.2f} | {max(v):.2f} | {d} | {'yes' if same else 'NO'} |")
    else:
        print(f"| {l} | `{env}` | 0 | - | - | - | - | NO (failed) |")
PY
nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu,power.draw --format=csv,noheader | sed 's/^/gpu after: /' | tee -a "$OUT/ab.txt"
if [ -n "${CHECK:-}" ]; then
  export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
  echo "== per-layer check vs one fp32 NumPy reference (cached in $OUT/ref.npz)" | tee -a "$OUT/ab.txt"
  for c in "${CFG[@]}"; do
    label=${c%%:*}; envs=${c#*:}
    rm -f "$OUT/dump_$label.bin"
    env $envs BONSAI_DUMP="$OUT/dump_$label.bin" timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$TOKS" 1 > "$OUT/check_$label.log" 2>&1
    ga=$(grep -o 'argmax [0-9]*; dumped' "$OUT/check_$label.log" | awk '{print $2}' | tr -d ';')
    ( cd "$ENG" && python3 check_layers.py "$MODEL" "$OUT/dump_$label.bin" "$TOKS" "$ga" --ref-cache "$OUT/ref.npz" --json "$OUT/check_$label.json" ) > "$OUT/check_$label.txt" 2>&1
    echo "$label: $(grep -E 'worst layer|LAYERS OK|FAILED' "$OUT/check_$label.txt" | tr '\n' ' ')" | tee -a "$OUT/ab.txt"
  done
  python3 - "$OUT" "${CFG[@]%%:*}" <<'PY' | tee -a "$OUT/ab.txt"
import json, sys
out, labels = sys.argv[1], sys.argv[2:]
d = {l: json.load(open(f"{out}/check_{l}.json")) for l in labels}
n = max(len(v["rel_err"]) for v in d.values())
print("per-layer relative error vs fp32 (%), index 0 = embedding:")
print("layer " + " ".join(f"{l:>10}" for l in labels))
for i in range(n):
    print(f"{i:5d} " + " ".join(f"{100 * d[l]['rel_err'][i]:10.3f}" if i < len(d[l]['rel_err']) else f"{'-':>10}" for l in labels))
print("worst " + " ".join(f"{100 * d[l]['worst']:10.3f}" for l in labels))
PY
  rm -f "$OUT"/dump_*.bin "$OUT/ref.npz"
fi
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -5
echo "results in $OUT"
