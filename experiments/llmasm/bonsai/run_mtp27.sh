#!/bin/bash
# 27B (PTQ1_0) with MTP drafts in bonsai_serve: one bundled laptop run, ~15 min, no sudo, needs the GPU to itself.
# Thread "Make the 27B practical" (branch claude/project-thread-o1hwaf). User 2026-12-07: "27B: MTP using the freed VRAM".
# The one-slot path (mtp27_kernels.cuh): one draft per pass, the draft column's DeltaNet update deferred to the next
# pass, 2-column ternary mat-vecs (bit-identical per column), MTP layer from the graft GGUF requantized to Q4_0.
# Output: ~/k5/out/<UTC>/run.log (+ engine logs, JSON).
#   1. REF  (~2 min) bonsai_pascal 48 greedy ids (the reference)
#   2. BASE (~3 min) bonsai_serve WITHOUT MTP (defaults: auto context): A host greedy vs REF, B GPU greedy, C reuse
#                    -> same-run decode tok/s of the one-token server
#   3. MTP  (~8 min) bonsai_serve BONSAI_MTP=<graft>: A host greedy (accepts drafts by the engine's rule) vs REF
#                    (exact / near-tie / genuine), B GPU greedy = A, C live reuse after a GEN that may end with a
#                    pending update, D long prompt + needle at the auto context; acceptance, tok/s, VRAM table
# STAGES="ref base mtp" picks stages.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
GRAFT=${GRAFT:-$HOME/1060/models/Ternary-Bonsai-2-27B-PTQ1_0-MTPgraft-Q8_0.gguf}
[ -f "$MODEL" ] || { echo "no 27B PTQ1_0 GGUF found; set MODEL=..."; exit 1; }
[ -f "$GRAFT" ] || { echo "no MTP graft GGUF at $GRAFT; set GRAFT=..."; exit 1; }
OUT=${OUT:-$HOME/k5/out/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
ts() { date -u +%H:%M:%S; }
echo "[$(ts)] run_mtp27: $(cd "$HERE" && git rev-parse --short HEAD 2>/dev/null)"; echo "model: $MODEL"; echo "mtp: $GRAFT"; echo "out: $OUT"
nvidia-smi --query-gpu=name,memory.used,memory.total,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader
. "$HERE/gpu_wait.sh"; gpu_wait
START=$(date +%s)
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true; }
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm -lpthread || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm -lpthread || exit 1
vmon() { ( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > "$OUT/vram_$1.txt" 2>/dev/null & VPID=$!; }
vpeak() { kill $VPID 2>/dev/null; echo "peak VRAM (nvidia-smi, MiB): $(sort -n "$OUT/vram_$1.txt" | tail -1) of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)"; }
STAGES=${STAGES:-"ref base mtp"}

if [[ " $STAGES " == *" ref "* ]]; then
echo; echo "===== [$(ts)] 1. REF: bonsai_pascal 48 greedy tokens ====="
TOKS=$(cd "$HERE" && python3 -c 'import sys, serve, serve27_check as c; t = serve.Tokenizer(serve.gguf_meta(sys.argv[1])); print(",".join(map(str, t.encode(c.PROMPT, add_bos=False))))' "$MODEL")
[ -n "$TOKS" ] || { echo "tokenize failed"; exit 1; }
vmon ref
timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" 48 1024 > "$OUT/ref.log" 2>&1; echo "bonsai_pascal exit $?"
vpeak ref
tr "\r" "\n" < "$OUT/ref.log" | grep -E 'uploaded in|prompt|decode|FAIL|DIE|error|refus'
REF=$(grep generated: "$OUT/ref.log" | sed 's/.*generated: //' | tr ' ' ',')
[ -n "$REF" ] || echo "no reference ids (see $OUT/ref.log)"
xid
fi

if [[ " $STAGES " == *" base "* ]]; then
echo; echo "===== [$(ts)] 2. BASE: bonsai_serve 27B, no MTP (one token per pass) ====="
gpu_wait; vmon base
timeout 900 python3 "$HERE/serve27_check.py" "$MODEL" "$HERE/bonsai_kernels.cubin" --ref "$REF" \
    --log "$OUT/base_engine.log" --json "$OUT/base.json"; echo "serve27_check exit $?"
vpeak base
grep -E 'DIE|error|refus|fault' "$OUT/base_engine.log" | head -5
xid
fi

if [[ " $STAGES " == *" mtp "* ]]; then
echo; echo "===== [$(ts)] 3. MTP: bonsai_serve 27B + MTP graft (1 draft, Q4_0 MTP layer, deferred DeltaNet update) ====="
gpu_wait; vmon mtp
BONSAI_MTP="$GRAFT" timeout 1500 python3 "$HERE/serve27_check.py" "$MODEL" "$HERE/bonsai_kernels.cubin" --ref "$REF" --long ${LONG:-65536} \
    --log "$OUT/mtp_engine.log" --json "$OUT/mtp.json"; echo "serve27_check exit $?"
vpeak mtp
grep -E 'DIE|error|refus|fault' "$OUT/mtp_engine.log" | head -5
xid
fi
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; log $OUT/run.log"
