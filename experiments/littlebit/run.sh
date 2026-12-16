#!/usr/bin/env bash
# LittleBit vs PTQ1_0 on one layer. Run on the laptop through the build queue:
#
#   forge queue run --note "LittleBit thread" -- ./run.sh cpu  MODEL.gguf [TENSOR]
#   forge queue run --note "LittleBit thread" -- ./run.sh gpu  MODEL.gguf
#   ./run.sh report
#
# cpu     reads one PTQ1_0 tensor, builds LittleBit factors at 0.3/0.55/0.7 BPW,
#         measures representation error. No GPU. Niced, LB_THREADS threads (2).
# gpu     builds and runs littlebit_bench and ptq1_0_bench. Refuses to start if
#         any other process is using the GPU (LB_ALLOW_SHARED_GPU=1 overrides).
#
# Environment: LLAMA = the llama.cpp fork's checkout with a CUDA build in
# $LLAMA/build (default ~/llama.cpp); LB_OUT = results folder (default
# ~/littlebit-runs/<date>); LB_FIT_STEPS = layer-wise fit steps (default 0);
# LB_ARCH = nvcc arch (default sm_61, GTX 1060).
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
stage="${1:-}"
model="${2:-}"
tensor="${3:-}"  # cpu stage only; gpu uses the tensor prepare chose
LLAMA="${LLAMA:-$HOME/llama.cpp}"
LB_OUT="${LB_OUT:-$HOME/littlebit-runs/$(date +%Y%m%d)}"
LB_THREADS="${LB_THREADS:-2}"
LB_FIT_STEPS="${LB_FIT_STEPS:-0}"
LB_ARCH="${LB_ARCH:-sm_61}"
mkdir -p "$LB_OUT"

need_model() { [[ -n "$model" && -f "$model" ]] || { echo "give the GGUF path" >&2; exit 2; }; }

gpu_free() {
    command -v nvidia-smi >/dev/null || { echo "nvidia-smi not found" >&2; exit 1; }
    nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
    local apps
    apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true)"
    if [[ -n "$apps" && "${LB_ALLOW_SHARED_GPU:-0}" != 1 ]]; then
        echo "The GPU is in use; not starting:" >&2
        echo "$apps" >&2
        exit 3
    fi
}

case "$stage" in
cpu)
    need_model
    python3 -I "$here/lbprep.py" list --model "$model" | tee "$LB_OUT/model-list.txt"
    args=(prepare --model "$model" --out "$LB_OUT" --fit-steps "$LB_FIT_STEPS")
    [[ -n "$tensor" ]] && args+=(--tensor "$tensor")
    OMP_NUM_THREADS="$LB_THREADS" OPENBLAS_NUM_THREADS="$LB_THREADS" MKL_NUM_THREADS="$LB_THREADS" \
        nice -n 19 python3 -I "$here/lbprep.py" "${args[@]}" 2> >(tee "$LB_OUT/prepare.log" >&2) >/dev/null
    echo "factors and prepare.jsonl in $LB_OUT"
    ;;
gpu)
    need_model
    gpu_free
    command -v nvcc >/dev/null || { echo "nvcc not found (CUDA toolkit)" >&2; exit 1; }
    nvcc -O3 -std=c++17 -arch="$LB_ARCH" -o "$LB_OUT/littlebit_bench" "$here/littlebit_bench.cu" -lcublas
    g++ -O2 -std=c++17 "$here/ptq1_0_bench.cpp" -I"$LLAMA/ggml/include" \
        -L"$LLAMA/build/bin" -lggml -lggml-base -Wl,-rpath,"$LLAMA/build/bin" -o "$LB_OUT/ptq1_0_bench"
    [[ -f "$LB_OUT/prepare.jsonl" ]] || { echo "run the cpu stage first" >&2; exit 2; }
    tensor="$(python3 -I -c 'import json,sys; print(json.loads(open(sys.argv[1]).readline())["tensor"])' "$LB_OUT/prepare.jsonl")"
    : > "$LB_OUT/gpu.jsonl"
    "$LB_OUT/ptq1_0_bench" --model "$model" --tensor "$tensor" --batch 1,4,8,512 | tee -a "$LB_OUT/gpu.jsonl"
    for f in "$LB_OUT"/lb-*.lbf; do
        gpu_free >/dev/null
        "$LB_OUT/littlebit_bench" --factors "$f" | tee -a "$LB_OUT/gpu.jsonl"
    done
    ;;
report)
    python3 -I "$here/lbprep.py" report "$LB_OUT"/prepare.jsonl "$LB_OUT"/gpu.jsonl --out "$LB_OUT/results.md"
    ;;
*)
    sed -n '2,20p' "$0"
    exit 2
    ;;
esac
