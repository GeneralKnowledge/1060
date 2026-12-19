#!/bin/bash
# UIO weight-reuse track, register item A: Qwen3-1.7B multi-sequence lockstep decode (QWEN3_NSEQ / prompts split by
# ';'): every weight matrix read once per step for N sequences (k_gemv_ms<N,R>). ~15-20 min.
#   X  exactness: each sequence's logits hash (64 generated positions) and ids must equal its SOLO run (standard
#      token-by-token engine, fused QKV) for N = 1/2/4/8 and R = 1/2/4 (rows per warp; R=4 not built for N=8).
#      Sequences use the 3 reference prompts cycled (different lengths: positions differ inside one step).
#   Y  speed on identical workloads, 2 rounds interleaved: solo decode (same prompts, 128 tokens) vs N = 1/2/4/8 x
#      R = 1/2/4: ms per step, tok/s per sequence, aggregate tok/s, weight GB/s. Reference only (not the same engine):
#      llama.cpp batched-bench TG 1/4/8 = 37.5 / 64.8 / 63.4 (bundle 2).
# Env: MODEL, PARTS ("X Y"). Log: ~/uio-runs/ms-<UTC>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/qwen3-1.7b/Qwen3-1.7B-BF16.gguf}
PARTS=${PARTS:-"X Y"}
OUT=${OUT:-$HOME/uio-runs/ms-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "== run_ms.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) parts: $PARTS"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL)"; exit 1; }
. "$HERE/../../llmasm/bonsai/gpu_wait.sh" 2>/dev/null && gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/qwen3_bf16" "$HERE/qwen3_bf16.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
BIN="$HERE/qwen3_bf16"; CUBIN="$HERE/bf16_kernels.cubin"; REF="$HERE/ref_fp32.json"
ids() { python3 -c "import json;print(','.join(map(str,json.load(open('$REF'))['runs'][$1]['prompt_ids'])))"; }
P=("$(ids 0)" "$(ids 1)" "$(ids 2)")
plist() { local n=$1 s="" i; for ((i = 0; i < n; i++)); do s+="${s:+;}${P[$((i % 3))]}"; done; echo "$s"; }
has() { case " $PARTS " in *" $1 "*) return 0;; esac; return 1; }
FAILS=0; CTX=512
CFGS="1:1 1:2 1:4 2:1 2:2 2:4 4:1 4:2 4:4 8:1 8:2"

if has X; then
  echo "== X. exactness: every sequence = its solo run (logits hash over 64 generated positions + ids)"
  declare -a SH SI
  for i in 0 1 2; do
    o=$(env QWEN3_FUSE=1 QWEN3_HASH=1 timeout 600 "$BIN" "$MODEL" "$CUBIN" "${P[$i]}" 64 $CTX 2>&1)
    SH[$i]=$(echo "$o" | sed -n 's/.*logits hash[^:]*: //p'); SI[$i]=$(echo "$o" | sed -n 's/.*generated: //p')
    echo "  solo p$i: hash ${SH[$i]:-none}"; [ -n "${SH[$i]}" ] || FAILS=$((FAILS+1))
  done
  for c in $CFGS; do
    n=${c%:*}; r=${c#*:}
    o=$(env QWEN3_NSEQ=$n QWEN3_HASH=1 QWEN3_MSR=$r timeout 900 "$BIN" "$MODEL" "$CUBIN" "$(plist $n)" 64 $CTX 2>&1)
    ok=0; bad=0
    for ((s = 0; s < n; s++)); do
      h=$(echo "$o" | sed -n "s/.*seq $s logits hash[^:]*: //p"); g=$(echo "$o" | sed -n "s/.*seq $s generated: //p")
      if [ -n "$h" ] && [ "$h" = "${SH[$((s % 3))]}" ] && [ "$g" = "${SI[$((s % 3))]}" ]; then ok=$((ok+1)); else bad=$((bad+1)); echo "    N$n R$r seq $s: hash ${h:-none} vs solo ${SH[$((s % 3))]}, ids $([ "$g" = "${SI[$((s % 3))]}" ] && echo equal || echo DIFFER)"; fi
    done
    echo "  N $n R $r: $ok/$n sequences identical to solo"
    [ $bad = 0 ] || { FAILS=$((FAILS+1)); echo "$o" | grep -E "FAIL|DIE|error" | head -3; }
  done
fi

if has Y; then
  echo "== Y. speed, identical workloads (prompts p0,p1,p2 cycled; 128 generated tokens per sequence), 2 rounds"
  for round in 1 2; do
    for i in 0 1 2; do echo "  r$round solo p$i: $(env QWEN3_FUSE=1 timeout 300 "$BIN" "$MODEL" "$CUBIN" "${P[$i]}" 128 $CTX 2>&1 | grep -m1 '\] decode ' | sed 's/^\[qwen3bf16\] //')"; done
    for c in $CFGS; do n=${c%:*}; r=${c#*:}
      echo "  r$round N $n R $r: $(env QWEN3_NSEQ=$n QWEN3_MSR=$r timeout 600 "$BIN" "$MODEL" "$CUBIN" "$(plist $n)" 128 $CTX 2>&1 | grep -m1 'multi-sequence decode:' | sed 's/^\[qwen3bf16\] multi-sequence decode: //')"
    done
  done | tee "$OUT/speed.txt"
  python3 - "$OUT/speed.txt" <<'PY'
import re, sys, collections, statistics as st
d = collections.defaultdict(list)
for l in open(sys.argv[1]):
    m = re.search(r"solo p\d: .*\(([\d.]+) tok/s", l)
    if m: d["solo"].append(float(m.group(1)))
    m = re.search(r"N (\d) R (\d): .*?([\d.]+) ms/step, ([\d.]+) tok/s per sequence, ([\d.]+) tok/s aggregate", l)
    if m: d[(int(m.group(1)), int(m.group(2)))].append((float(m.group(3)), float(m.group(4)), float(m.group(5))))
solo = st.median(d["solo"]) if d["solo"] else float("nan")
print(f"SUMMARY solo decode median {solo:.2f} tok/s ({len(d['solo'])} runs)")
for k in sorted(x for x in d if x != "solo"):
    v = d[k]; ms = st.median(a for a, _, _ in v); per = st.median(b for _, b, _ in v); agg = st.median(c for _, _, c in v)
    print(f"SUMMARY N {k[0]} R {k[1]}: {ms:.2f} ms/step, {per:.2f} tok/s per sequence, {agg:.2f} aggregate = {agg / solo:.2f}x solo (runs {len(v)})")
PY
fi
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo FAIL) (FAILS=$FAILS) out $OUT"
