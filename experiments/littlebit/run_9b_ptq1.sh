#!/bin/bash
# Bonsai-9B, lossless smaller in VRAM: repack Q2_0 (2.25 bpw) -> PTQ1_0 (1.75 bpw) and run both in our
# no-CUDA engine (bonsai_pascal, no MTP) on the same prompts. About 10-15 min (first run converts, ~2.0 GB file).
#   OUT=dir  M9=Q2_0 gguf  P9=PTQ1_0 output path  NGEN (128)
# Reports: lossless check, decode tok/s, prompt time, peak VRAM, and where the greedy ids first differ
# (identical / near-tie / genuine is judged afterwards; this script only prints the first split).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="$HERE/../llmasm/bonsai"
M9=${M9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
P9=${P9:-$HOME/1060/models/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
OUT=${OUT:-$HOME/littlebit-runs/9b-ptq1-$(date -u +%Y%m%dT%H%M%SZ)}
NGEN=${NGEN:-128}
mkdir -p "$OUT"
echo "=== 9B lossless repack: $M9 -> $P9"
[ -f "$M9" ] || { echo "9B Q2_0 not found"; exit 1; }
if [ ! -f "$P9" ]; then
    nice -n 19 python3 "$HERE/ternary_repack.py" "$M9" "$P9" || { echo "repack FAILED (not lossless or error)"; exit 1; }
else echo "using existing $P9"; fi
nice -n 19 python3 "$HERE/ternary_repack.py" --verify "$M9" "$P9" || { echo "VERIFY FAILED: not running the engine on it"; exit 1; }
ls -l "$M9" "$P9"
. "$ENG/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_pascal" "$ENG/bonsai_pascal.c" -lm || exit 1
# one short prompt per kind; ids from the PrismML fork's tokenizer if present, else the fixed France prompt
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683-k1/build/bin $HOME/1060/backends/builds/prism-d7b289683/build/bin 2>/dev/null | head -1)}
PROMPTS=("The capital of France is" "def fibonacci(n):" "Q: A shop sells pens at 3 for 2 pounds. How much do 12 pens cost? A:")
run() {  # model tag toks i
    ( while sleep 1; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > "$OUT/vram_$2_$4.txt" 2>/dev/null & local vp=$!
    [ "$2" = q2 ] && export BONSAI_PF_SCALE=32 || unset BONSAI_PF_SCALE   # same per-32 prefill activation scales as the PTQ1_0 path
    timeout 600 "$ENG/bonsai_pascal" "$1" "$ENG/bonsai_kernels.cubin" "$3" "$NGEN" 1024 2>&1 | tr "\r" "\n" > "$OUT/run_$2_$4.log"
    local rc=$?; kill $vp 2>/dev/null
    echo "$2 prompt $4: $(grep -E 'run 1: decode' "$OUT/run_$2_$4.log" | sed 's/.*decode/decode/') | $(grep -E 'run 1: prompt' "$OUT/run_$2_$4.log" | sed 's/.*prompt/prompt/') | peak VRAM $(sort -n "$OUT/vram_$2_$4.txt" | tail -1) MiB"
    grep -iE "DIE|error|fault|unsupported" "$OUT/run_$2_$4.log" | head -3
}
for i in 0 1 2; do
    P=${PROMPTS[$i]}; TOKS=""
    [ -x "$FORK/llama-tokenize" ] && TOKS=$("$FORK/llama-tokenize" -m "$M9" -p "$P" --ids 2>/dev/null | tail -1 | tr -d '[] ')
    [ -z "$TOKS" ] && { [ $i = 0 ] && TOKS="760,6511,314,9338,369" || continue; }
    echo "--- prompt $i: \"$P\" -> $TOKS"
    run "$M9" q2 "$TOKS" $i
    run "$P9" ptq1 "$TOKS" $i
    python3 - "$OUT/run_q2_$i.log" "$OUT/run_ptq1_$i.log" <<'EOF'
import sys
def ids(p):
    for l in open(p):
        if "argmax per position:" in l: return [int(x) for x in l.split(":", 1)[1].split(",") if x.strip()]
    return []
a, b = ids(sys.argv[1]), ids(sys.argv[2])
if not a or not b: print("ids: MISSING (a run failed)"); sys.exit()
k = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
print(f"ids: identical {len(a)}/{len(a)}" if k is None and len(a) == len(b) else f"ids: first split at position {k} of {len(a)} (q2 {a[k]}, ptq1 {b[k]})")
EOF
done
echo "--- context capacity: bonsai_serve max_ctx auto (KV fills the free VRAM) for each format, then QUIT"
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_serve" "$ENG/bonsai_serve.c" -lm -lpthread || echo "bonsai_serve build FAILED"
for f in q2:$M9 ptq1:$P9; do
    tag=${f%%:*}; m=${f#*:}
    gpu_wait
    echo QUIT | timeout 600 "$ENG/bonsai_serve" "$m" "$ENG/bonsai_kernels.cubin" auto 2>&1 | tr "\r" "\n" > "$OUT/serve_auto_$tag.log"
    echo "$tag: $(grep -E 'max_ctx auto:|kv cache:|^READY' "$OUT/serve_auto_$tag.log" | tr '\n' ' ')"
    grep -iE "DIE|error|fault" "$OUT/serve_auto_$tag.log" | head -3
done
echo "--- kernel GB/s on 9B tensors (PTQ1_0 repack vs Q2_0)"
MODEL="$P9" timeout 600 "$ENG/run_ptq1_bench.sh" blk.0.ffn_down.weight blk.0.ffn_gate.weight blk.3.attn_q.weight output.weight 2>&1 | grep -E "^\S|k_ptq1_r4 |k_ptq1_r8 " | head -20
MODEL="$M9" timeout 300 "$ENG/run_q2_bench.sh" blk.0.ffn_down.weight blk.0.ffn_gate.weight blk.3.attn_q.weight output.weight 2>&1 | grep -E "^\S|k_q2_r4 " | head -20
