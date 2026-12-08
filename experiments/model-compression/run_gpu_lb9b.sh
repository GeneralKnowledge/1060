#!/bin/bash
# GPU check for PR 29: can a below-ternary format run fast on the GTX 1060?
# Times LittleBit-2 packed-bit kernels (0.55 / 0.7 bpw, factors prepared in the cloud from the real
# Bonsai-9B blk.16.ffn_gate: results/bonsai-9b/lb-factors/) against our no-CUDA engine's Q2_0 kernels
# on the same 12288 x 4096 matrix. GPU only, a few minutes; no CPU factorisation on the laptop.
#
#   cd ~/1060-lb && git fetch -q origin claude/project-thread-6yln6k && git checkout -q --detach FETCH_HEAD
#   experiments/model-compression/run_gpu_lb9b.sh       # prints results.md at the end
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
LB="$HERE/../littlebit"
ENG="$HERE/../llmasm/bonsai"
M9=${M9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${OUT:-$HOME/littlebit-runs/lb9b-$(date -u +%Y%m%dT%H%M%SZ)}
mkdir -p "$OUT"; cp "$HERE"/results/bonsai-9b/lb-factors/* "$OUT/"
exec > >(tee "$OUT/run.log") 2>&1
echo "lb9b gpu check $(git -C "$HERE" rev-parse --short HEAD) -> $OUT"
nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw --format=csv,noheader
apps="$(nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null || true)"
[[ -n "$apps" ]] && { echo "GPU busy ($apps): stopping"; exit 1; }
[[ -f "$M9" ]] || { echo "model not found: $M9"; exit 1; }
TENSOR=blk.16.ffn_gate.weight
fails=0
NVCC=$(command -v nvcc || ls /usr/lib/nvidia-cuda-toolkit/bin/nvcc 2>/dev/null || true)
CCBIN=""; command -v g++-12 >/dev/null && CCBIN="-ccbin g++-12"
: > "$OUT/gpu.jsonl"
MODEL="$M9" timeout 900 "$ENG/run_q2_bench.sh" "$TENSOR" > "$OUT/engine.txt" 2>&1 || { echo "engine bench exit $?"; fails=$((fails+1)); }
python3 - "$OUT/engine.txt" "$OUT/prepare.jsonl" >> "$OUT/gpu.jsonl" <<'PY'
import json, re, sys
p0 = json.loads(open(sys.argv[2]).readline())
for line in open(sys.argv[1]):
    m = re.match(r"\s+(k_\w+)\s+(?:T=(\d+)\s+|(\d+) col\s+)?(ok|BAD)\b.*?([\d.]+) us", line)
    if not m:
        continue
    batch = int(m.group(2) or m.group(3) or (2 if "for 2 columns" in line else 1))
    print(json.dumps({"tool": "engine_bench", "kernel": "engine " + m.group(1) + ("" if m.group(4).strip() == "ok" else " (BAD)"),
                      "source": p0["tensor"], "batch": batch, "us_median": float(m.group(5)),
                      "weight_bytes": p0["weight_bytes"], "rel_err": float("nan"), "device": "GTX 1060 no-CUDA engine"}))
PY
echo "engine rows: $(grep -c engine_bench "$OUT/gpu.jsonl")"
if [[ -n "$NVCC" ]] && $NVCC -O3 -std=c++17 -arch=sm_61 $CCBIN -o "$OUT/littlebit_bench" "$LB/littlebit_bench.cu" -lcublas; then
    for f in "$OUT"/lb-*.lbf; do timeout 600 "$OUT/littlebit_bench" --factors "$f" >> "$OUT/gpu.jsonl" || { echo "littlebit_bench $f exit $?"; fails=$((fails+1)); }; done
else echo "littlebit_bench build FAILED or no nvcc"; fails=$((fails+1)); fi
sed -i -E 's/: *-?(NaN|nan|inf|-inf)([,}])/: null\2/g' "$OUT/gpu.jsonl"   # bare NaN breaks the report parser
python3 "$LB/lbprep.py" report "$OUT/prepare.jsonl" "$OUT/gpu.jsonl" --out "$OUT/results.md" > /dev/null
cat "$OUT/results.md"
echo "FAILURES: $fails"
