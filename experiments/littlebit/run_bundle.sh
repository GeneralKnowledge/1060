#!/bin/bash
# LittleBit vs our ternary formats: one combined laptop run (CPU + GPU), 27B and 9B, about 75-90 min in all.
# Part family first: lossless Q2_0 -> PTQ1_0 for Bonsai 4B/9B/27B in our engine (run_ptq1_family.sh, ~40-50 min).
# PARTS=family runs only that. Part compat (~10-20 min, CPU): PTQ1_0 compatibility classes for every local GGUF.
#
#   cd ~/1060-lb && git fetch -q origin claude/project-thread-0fny9m && git checkout -q --detach FETCH_HEAD
#   experiments/littlebit/run_bundle.sh            # prints SUMMARY.md at the end
#
# Per model (27B PTQ1_0 middle-layer largest matrix; 9B Q2_0 same rule):
#   1. lbprep list     whole-model size at 0.3/0.55/0.7 BPW                   (CPU, seconds)
#   2. lbprep entropy  lossless bound: entropy of the ternary codes, every 8th layer (CPU, ~1-3 min)
#   3. lbprep prepare  LittleBit-2 factors for one layer at 0.3/0.55/0.7 BPW, weight/output error,
#                      and the lossless size with the factors as side information (CPU, 2 threads, niced)
#   4. GPU (only if no other compute process): our no-CUDA engine's mat-vec/GEMM on the same tensor
#      (ptq1_bench / q2_bench), the PrismML fork's ggml_mul_mat if LLAMA is found, and the LittleBit
#      packed-bit kernels (littlebit_bench, nvcc + cuBLAS) on each factor file.
#   5. lbprep report   results.md per model; SUMMARY.md for both.
#
# Env: M27, M9 (GGUF paths), LB_OUT (results dir), LB_FIT_STEPS (default 0), LB_THREADS (2),
#      LLAMA (fork source dir with build/bin/libggml*.so; skipped if not found), PARTS ("27b 9b").
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="$HERE/../llmasm/bonsai"
M27=${M27:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | head -1)}
M9=${M9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT=${LB_OUT:-$HOME/littlebit-runs/$(date -u +%Y%m%dT%H%M%SZ)}
FIT=${LB_FIT_STEPS:-0}
TH=${LB_THREADS:-2}
PARTS=${PARTS:-"family 27b 9b"}
mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "littlebit bundle $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) -> $OUT"
nvidia-smi --query-gpu=name,driver_version,memory.used,clocks.sm,clocks.mem,power.draw --format=csv,noheader 2>/dev/null

gpu_free() {
    local apps
    apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null || true)"
    if [[ -n "$apps" && "${LB_ALLOW_SHARED_GPU:-0}" != 1 ]]; then echo "GPU busy, skipping GPU step: $apps"; return 1; fi
}

# nvcc: PATH, then the Ubuntu toolkit; the lab builds CUDA with g++-12
NVCC=$(command -v nvcc || ls /usr/lib/nvidia-cuda-toolkit/bin/nvcc 2>/dev/null || true)
CCBIN=""; command -v g++-12 >/dev/null && CCBIN="-ccbin g++-12"
LBB=""
if [[ -n "$NVCC" ]]; then
    if $NVCC -O3 -std=c++17 -arch=sm_61 $CCBIN -o "$OUT/littlebit_bench" "$HERE/littlebit_bench.cu" -lcublas; then LBB="$OUT/littlebit_bench"
    else echo "littlebit_bench build FAILED"; fi
else echo "nvcc not found: LittleBit GPU kernels skipped"; fi

# PrismML fork (optional reference): source dir with ggml/include and build/bin/libggml.so
LLAMA=${LLAMA:-}
if [[ -z "$LLAMA" ]]; then
    for c in $HOME/1060/backends/src/* $HOME/1060/backends/builds/* $HOME/llama.cpp $HOME/buun-llama-cpp; do
        [[ -f "$c/ggml/include/ggml.h" && -n "$(ls $c/build/bin/libggml.so* 2>/dev/null)" ]] && { LLAMA=$c; break; }
    done
fi
FB=""
if [[ -n "$LLAMA" ]]; then
    g++ -O2 -std=c++17 "$HERE/ptq1_0_bench.cpp" -I"$LLAMA/ggml/include" -L"$LLAMA/build/bin" -lggml -lggml-base \
        -Wl,-rpath,"$LLAMA/build/bin" -o "$OUT/ptq1_0_bench" && FB="$OUT/ptq1_0_bench" || echo "fork bench build FAILED ($LLAMA)"
else echo "no fork checkout with shared libggml found (set LLAMA=...): fork reference skipped"; fi

for part in $PARTS; do
    if [[ $part == compat ]]; then   # PTQ1_0 compatibility survey of every local GGUF (CPU only, writes no models)
        mkdir -p "$OUT/compat"
        export GGUF_PY=${GGUF_PY:-$(ls -d $HOME/1060/backends/*/gguf-py $HOME/1060/backends/*/*/gguf-py 2>/dev/null | head -1)}
        for m in $(ls -S $HOME/1060/models/*.gguf 2>/dev/null | grep -viE 'mmproj|repack' | tac); do
            echo "--- $(basename "$m")"
            nice -n 19 python3 "$HERE/ptq1_compat.py" "$m" --json "$OUT/compat/$(basename "$m" .gguf).jsonl" \
                > "$OUT/compat/$(basename "$m" .gguf).txt" 2>&1 || echo "compat FAILED on $m"
            grep -v '^{' "$OUT/compat/$(basename "$m" .gguf).txt" | tail -8
        done 2>&1 | tee "$OUT/compat.txt"
        continue
    fi
    if [[ $part == family ]]; then   # lossless Q2_0 -> PTQ1_0 for 4B/9B/27B in our engine (run_ptq1_family.sh)
        OUT="$OUT/family" "$HERE/run_ptq1_family.sh" 2>&1 | tee "$OUT/family.txt" | grep -vE "^\s*$"
        continue
    fi
    case $part in 27b) M=$M27; EB=ptq1;; 9b) M=$M9; EB=q2;; *) echo "unknown part $part"; continue;; esac
    D="$OUT/$part"; mkdir -p "$D"
    echo; echo "=== $part: $M"
    [[ -f "$M" ]] || { echo "model not found, skipped"; continue; }
    T0=$(date +%s)
    python3 "$HERE/lbprep.py" list --model "$M" | tee "$D/model-list.txt"
    nice -n 19 python3 "$HERE/lbprep.py" entropy --model "$M" --every 8 > "$D/entropy.jsonl" || echo "entropy FAILED"
    tail -1 "$D/entropy.jsonl"
    AV=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    [[ $AV -lt 3500 ]] && { echo "only $AV MB RAM available; prepare needs ~3 GB on a 27B FFN layer: skipped"; continue; }
    OMP_NUM_THREADS=$TH OPENBLAS_NUM_THREADS=$TH MKL_NUM_THREADS=$TH nice -n 19 \
        python3 "$HERE/lbprep.py" prepare --model "$M" --out "$D" --itq yes --fit-steps "$FIT" > /dev/null \
        || { echo "prepare FAILED"; continue; }
    echo "CPU part $part: $(( $(date +%s) - T0 )) s"
    TENSOR=$(python3 -c 'import json,sys; print(json.loads(open(sys.argv[1]).readline())["tensor"])' "$D/prepare.jsonl")
    : > "$D/gpu.jsonl"
    if gpu_free; then
        # our engine on the same tensor; its text output is turned into report rows
        MODEL="$M" timeout 900 "$ENG/run_${EB}_bench.sh" "$TENSOR" > "$D/engine.txt" 2>&1 || echo "engine bench exit $?"
        python3 - "$D/engine.txt" "$D/prepare.jsonl" >> "$D/gpu.jsonl" <<'EOF'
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
EOF
        grep -c engine_bench "$D/gpu.jsonl" | sed 's/^/engine rows: /'
        [[ -n "$FB" ]] && { timeout 600 "$FB" --model "$M" --tensor "$TENSOR" --batch 1,4,8,512 >> "$D/gpu.jsonl" || echo "fork bench exit $?"; }
        if [[ -n "$LBB" ]]; then
            for f in "$D"/lb-*.lbf; do gpu_free && { timeout 600 "$LBB" --factors "$f" >> "$D/gpu.jsonl" || echo "littlebit_bench $f exit $?"; }; done
        fi
    fi
    python3 "$HERE/lbprep.py" report "$D/entropy.jsonl" "$D/prepare.jsonl" "$D/gpu.jsonl" --out "$D/results.md" > /dev/null
    echo "part $part done in $(( $(date +%s) - T0 )) s"
done

{
    echo "# LittleBit bundle $(date -u +%FT%TZ), commit $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null)"
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null
    [[ -f "$OUT/compat.txt" ]] && { echo; echo "## PTQ1_0 compatibility of every local model"; echo '```'; cat "$OUT/compat.txt"; echo '```'; }
    [[ -f "$OUT/family.txt" ]] && { echo; echo "## Lossless Q2_0 -> PTQ1_0 across the Bonsai family, in our engine"; echo '```'; cat "$OUT/family.txt"; echo '```'; }
    for part in $PARTS; do [[ -f "$OUT/$part/results.md" ]] && { echo; echo "## $part"; cat "$OUT/$part/results.md"; }; done
    echo; echo "## problems"; grep -E "FAILED|BAD|exit [1-9]|skipped|busy|Xid" "$OUT/run.log" || echo none
} > "$OUT/SUMMARY.md"
cat "$OUT/SUMMARY.md"
