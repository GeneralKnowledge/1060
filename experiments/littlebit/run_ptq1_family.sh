#!/bin/bash
# Lossless Q2_0 -> PTQ1_0 repack across the Bonsai family (4B, 9B, 27B), measured in our no-CUDA engine.
#   FAMILY="4b 9b 27b" (default)   OUT=dir   NGEN=128   M4/M9/M27Q2/M27P (model paths)
# Per model:
#   survey   every tensor: Q2_0 tensors that convert exactly / refused (and why), share of the file, bytes saved
#   repack   ternary_repack.py (refuses unless exact) + --verify (independent whole-file check)   = WEIGHT-LEVEL
#   engine   bonsai_pascal (no MTP) on 3 prompts, Q2_0 vs PTQ1_0: decode tok/s, prompt time, peak VRAM, greedy
#            ids (identical, or first split position)                                             = INFERENCE-LEVEL
#   capacity bonsai_serve max_ctx auto per format (context that fits the free VRAM)
#   27B: its Q2_0 (7.6 GB) cannot be resident on the 6 GB card, so the engine A/B is our repack vs PrismML's
#        published PTQ1_0 file (values compared with --verify --values-only first).
# Exit status = number of failed checks; splits in greedy ids are reported, not failed (classified later).
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="$HERE/../llmasm/bonsai"
MD=${MD:-$HOME/1060/models}
FORCE=${FORCE:-}
M4=${M4:-$MD/Ternary-Bonsai-2-4B-Q2_0.gguf}
M9=${M9:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
M27Q2=${M27Q2:-$(ls $MD/*27B*Q2_0*.gguf 2>/dev/null | grep -viE 'ptq|pq2|repack' | head -1)}
M27P=${M27P:-$(ls $MD/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v repack | head -1)}
FAMILY=${FAMILY:-"4b 9b 27b"}
OUT=${OUT:-$HOME/littlebit-runs/family-$(date -u +%Y%m%dT%H%M%SZ)}
NGEN=${NGEN:-128}
mkdir -p "$OUT"
FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
. "$ENG/gpu_wait.sh"
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_pascal" "$ENG/bonsai_pascal.c" -lm || { echo "FAIL: bonsai_pascal build"; exit 99; }
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_serve" "$ENG/bonsai_serve.c" -lm -lpthread || { echo "FAIL: bonsai_serve build"; exit 99; }
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683-k1/build/bin $HOME/1060/backends/builds/prism-d7b289683/build/bin 2>/dev/null | head -1)}
PROMPTS=("The capital of France is" "def fibonacci(n):" "Q: A shop sells pens at 3 for 2 pounds. How much do 12 pens cost? A:")

engine() {  # model tag prompt-index toks ; prints one line, sets IDS_<tag>
    local m=$1 tag=$2 i=$3 toks=$4 log="$OUT/$CUR/run_${2}_$3.log"
    gpu_wait
    ( while sleep 1; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > "$OUT/$CUR/vram_${tag}_$i.txt" 2>/dev/null & local vp=$!
    # same per-32 prefill activation scales for both formats (Q2_0 defaults to per-64 for the 9B)
    BONSAI_PF_SCALE=32 timeout 900 "$ENG/bonsai_pascal" "$m" "$ENG/bonsai_kernels.cubin" "$toks" "$NGEN" 1024 > "$log.raw" 2>&1
    local rc=$?; kill $vp 2>/dev/null; wait $vp 2>/dev/null
    tr "\r" "\n" < "$log.raw" > "$log"; rm -f "$log.raw"
    [ $rc = 0 ] || fail "$CUR $tag prompt $i: engine exit $rc ($(tail -2 "$log" | tr '\n' ' '))"
    echo "  $tag p$i: $(grep -E 'run 1: decode' "$log" | sed 's/.*decode/decode/') | $(grep -E 'run 1: prompt' "$log" | sed 's/.*prompt/prompt/') | peak VRAM $(sort -n "$OUT/$CUR/vram_${tag}_$i.txt" | tail -1) MiB"
}
compare_ids() {  # logA logB label
    python3 - "$1" "$2" "$3" <<'EOF'
import sys
def ids(p):
    try:
        for l in open(p):
            if "argmax per position:" in l: return [int(x) for x in l.split(":", 1)[1].split(",") if x.strip()]
    except OSError: pass
    return []
a, b = ids(sys.argv[1]), ids(sys.argv[2])
if not a or not b or len(a) != len(b):
    print(f"  ids {sys.argv[3]}: MISSING/INCOMPLETE ({len(a)} vs {len(b)})"); sys.exit(1)
k = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
print(f"  ids {sys.argv[3]}: " + (f"IDENTICAL {len(a)}/{len(a)}" if k is None else f"SPLIT at position {k} of {len(a)} ({a[k]} vs {b[k]})"))
EOF
}
capacity() {  # model tag
    gpu_wait
    echo QUIT | timeout 900 "$ENG/bonsai_serve" "$1" "$ENG/bonsai_kernels.cubin" auto > "$OUT/$CUR/serve_auto_$2.log.raw" 2>&1
    local rc=$?; tr "\r" "\n" < "$OUT/$CUR/serve_auto_$2.log.raw" > "$OUT/$CUR/serve_auto_$2.log"; rm -f "$OUT/$CUR/serve_auto_$2.log.raw"
    [ $rc = 0 ] || fail "$CUR $2: bonsai_serve auto exit $rc ($(tail -2 "$OUT/$CUR/serve_auto_$2.log" | tr '\n' ' '))"
    echo "  capacity $2: $(grep -E 'max_ctx auto:|^READY' "$OUT/$CUR/serve_auto_$2.log" | tr '\n' ' ')"
}
toks_for() {  # model prompt-index
    local t=""
    [ -x "$FORK/llama-tokenize" ] && t=$("$FORK/llama-tokenize" -m "$1" -p "${PROMPTS[$2]}" --ids 2>/dev/null | tail -1 | tr -d '[] ')
    [ -z "$t" ] && [ "$2" = 0 ] && t="760,6511,314,9338,369"
    echo "$t"
}

for CUR in $FAMILY; do
    case $CUR in 4b) SRC=$M4;; 9b) SRC=$M9;; 27b) SRC=$M27Q2;; *) echo "unknown $CUR"; continue;; esac
    mkdir -p "$OUT/$CUR"; T0=$(date +%s)
    echo; echo "=== $CUR: ${SRC:-not found}"
    [ -n "$SRC" ] && [ -f "$SRC" ] || { fail "$CUR: Q2_0 source not found"; continue; }
    DST="$MD/$(basename "$SRC" .gguf | sed 's/Q2_0/PTQ1_0-repack/').gguf"
    [ "$DST" = "$MD/$(basename "$SRC")" ] && DST="$MD/$(basename "$SRC" .gguf)-PTQ1_0-repack.gguf"
    nice -n 19 python3 "$HERE/ternary_repack.py" --survey "$SRC" | tee "$OUT/$CUR/survey.txt" | grep -v '^{'
    [ "${PIPESTATUS[0]}" = 0 ] || fail "$CUR: survey found refused tensors (see survey.txt)"
    if [ ! -f "$DST" ]; then
        nice -n 19 python3 "$HERE/ternary_repack.py" "$SRC" "$DST" | tail -1 || { fail "$CUR: repack refused or failed"; continue; }
    else echo "  using existing $DST"; fi
    nice -n 19 python3 "$HERE/ternary_repack.py" --verify "$SRC" "$DST" || { fail "$CUR: VERIFY (weight level)"; continue; }
    ls -l "$SRC" "$DST" | awk '{print "  " $5 " " $9}'
    if [ "$CUR" = 27b ]; then
        [ -n "$M27P" ] && [ -f "$M27P" ] || { echo "  no published 27B PTQ1_0 file: engine A/B skipped"; continue; }
        nice -n 19 python3 "$HERE/ternary_repack.py" --verify "$M27P" "$DST" --values-only \
            || fail "27b: repack values differ from PrismML's published PTQ1_0"
        A=$M27P; B=$DST; TA=prism; TB=repack; NP=1
    else
        A=$SRC; B=$DST; TA=q2; TB=ptq1; NP=3
    fi
    for ((i = 0; i < NP; i++)); do
        T=$(toks_for "$SRC" $i); [ -z "$T" ] && continue
        echo "  prompt $i: \"${PROMPTS[$i]}\" -> $T"
        engine "$A" $TA $i "$T"; engine "$B" $TB $i "$T"
        compare_ids "$OUT/$CUR/run_${TA}_$i.log" "$OUT/$CUR/run_${TB}_$i.log" "$TA vs $TB p$i" || fail "$CUR p$i: ids missing"
    done
    [ "$CUR" != 27b ] && { capacity "$A" $TA; capacity "$B" $TB; }
    echo "  $CUR done in $(( $(date +%s) - T0 )) s"
done
echo; echo "family run: $FAILS failed checks"
exit $FAILS
