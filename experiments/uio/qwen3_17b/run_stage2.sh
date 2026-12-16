#!/bin/bash
# UIO / FP16-R step 2: kernel-native weight tiles for Qwen3-1.7B BF16 (QWEN3_PACK=R, QWEN3_UNROLL=U). ~25-30 min.
# Every config runs with fused q|k|v and gate|up launches (stage 1's faster mode, QWEN3_FUSE=1).
#   base   = stage 1 kernels (row-major, PACK=0)          r1u1 = row-major, new tile kernel (must match base speed)
#   r1u4   = row-major, 4 chunks of loads in flight       r2u1/r2u4/r4u1/r4u4 = packed 2- or 4-row tiles
# Per config: 3 prompts x 128 tokens (decode tok/s, ids vs the fp32 reference), interleaved (prompt-major) so drift
# hits every config alike; then the logits hash on prompt 0 / 64 tokens, which must equal base's (bit-identical);
# and the packed-layout hash, which must be the same in every run of the same R (reproducible packing).
# Env: MODEL, CONFIGS. Log: ~/uio-runs/stage2-<UTC>/run.log
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/qwen3-1.7b/Qwen3-1.7B-BF16.gguf}
CONFIGS=${CONFIGS:-"base r1u1 r1u4 r2u1 r2u4 r4u1 r4u4"}
OUT=${OUT:-$HOME/uio-runs/stage2-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee "$OUT/run.log") 2>&1
echo "== run_stage2.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) configs: $CONFIGS"
[ -f "$MODEL" ] || { echo "RESULT: FAIL (missing $MODEL: run run_stage0.sh first)"; exit 1; }
. "$HERE/../../llmasm/bonsai/gpu_wait.sh" 2>/dev/null && gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$HERE/qwen3_bf16" "$HERE/qwen3_bf16.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }
BIN="$HERE/qwen3_bf16"; CUBIN="$HERE/bf16_kernels.cubin"; REF="$HERE/ref_fp32.json"
ids() { python3 -c "import json,sys;print(','.join(map(str,json.load(open('$REF'))['runs'][$1]['prompt_ids'])))"; }
envof() { case $1 in base) echo "QWEN3_PACK=0";; r*u*) r=${1#r}; echo "QWEN3_PACK=${r%u*} QWEN3_UNROLL=${r#*u}";; esac; }
FAILS=0
for i in 0 1 2; do
  echo "== prompt $i"
  for c in $CONFIGS; do
    o=$(env QWEN3_FUSE=1 $(envof $c) timeout 300 "$BIN" "$MODEL" "$CUBIN" "$(ids $i)" 128 2048 2>&1); rc=$?
    g=$(echo "$o" | sed -n 's/.*generated: //p')
    [ $rc != 0 ] || [ -z "$g" ] && { echo "  $c p$i: FAILED rc $rc"; echo "$o" | tail -5; FAILS=$((FAILS+1)); continue; }
    echo "$g" > "$OUT/ids_${c}_p$i.txt"
    echo "$o" | sed -n 's/.*packed layout hash[^:]*: //p' >> "$OUT/packhash_$c.txt"
    d=$(echo "$o" | grep -m1 "\] decode " | sed 's/^\[qwen3bf16\] //')
    echo "  $c p$i: $d | $(python3 "$HERE/compare_ref.py" "$REF" $i "$g")" | tee -a "$OUT/speed.txt"
  done
done
echo "== ids vs base"
for c in $CONFIGS; do [ $c = base ] && continue
  for i in 0 1 2; do cmp -s "$OUT/ids_base_p$i.txt" "$OUT/ids_${c}_p$i.txt" || { echo "  $c p$i: ids DIFFER from base"; FAILS=$((FAILS+1)); }; done
done
echo "== packed layout hash (same R must give the same bytes every run)"
for c in $CONFIGS; do f="$OUT/packhash_$c.txt"; [ -s "$f" ] || continue
  n=$(sort -u "$f" | wc -l); echo "  $c: $(sort -u "$f" | tr '\n' ' ')($n distinct over $(wc -l < "$f") runs)"; [ $n = 1 ] || FAILS=$((FAILS+1))
done
echo "== logits hash, prompt 0, 64 tokens (must equal base)"
hb=""
for c in $CONFIGS; do
  h=$(env QWEN3_HASH=1 QWEN3_FUSE=1 $(envof $c) timeout 600 "$BIN" "$MODEL" "$CUBIN" "$(ids 0)" 64 2048 2>&1 | sed -n 's/.*logits hash[^:]*: //p')
  [ $c = base ] && hb=$h
  echo "  $c: ${h:-none} $([ -n "$h" ] && [ "$h" = "$hb" ] && echo '= base' || echo 'DIFFERENT')"
  [ -n "$h" ] && [ "$h" = "$hb" ] || FAILS=$((FAILS+1))
done
echo "== decode tok/s summary (mean of 3 prompts)"
python3 -c '
import re,sys,collections
d=collections.defaultdict(list)
for l in sys.stdin:
    m=re.match(r"\s+(\S+) p\d: .*?([\d.]+) tok/s",l)
    if m: d[m.group(1)].append(float(m.group(2)))
b=sum(d["base"])/len(d["base"]) if d.get("base") else None
for k,v in d.items():
    a=sum(v)/len(v); print(f"  {k:5s} {a:6.2f} tok/s" + (f"  {a/b:.3f}x base" if b else ""))' < "$OUT/speed.txt"
echo "RESULT: $([ $FAILS = 0 ] && echo PASS || echo FAIL) ($FAILS failures; out $OUT)"
