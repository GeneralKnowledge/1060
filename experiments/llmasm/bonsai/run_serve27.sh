#!/bin/bash
# 27B (PTQ1_0) in server mode: one bundled laptop run, ~15 min, no sudo, needs the GPU to itself.
# Thread "Make the 27B practical" (branch claude/project-thread-o1hwaf), user choice 2026-12-06 "context first, MTP after".
# Output: ~/k4/out/<UTC>/run.log (+ engine logs, JSON beside it).
#   1. REF  (~2 min)  bonsai_pascal 27B, 48 greedy tokens on the usual prompt (batched prefill, fp32 KV): the reference ids
#                     + its VRAM reconciliation (the upload code moved to ptq1_upload.h: same numbers expected)
#   2. SERVE (~8 min) bonsai_serve defaults for PTQ1_0: one-slot DeltaNet state in place, fp16 KV, context = what the
#                     free VRAM holds (auto), batched prefill, no checkpoints. serve27_check.py: A host-greedy ids vs REF
#                     (exact / near-tie / genuine), B GPU-greedy after RESET = A, C prompt reuse ("live"), D long prompt
#                     at (almost) the full context with a needle: TTFT, decode tok/s at depth. VRAM reconciliation table.
#   4. LOAD (~7 min)  load_bench: where the 27B's load time goes and which upload path is fastest (repack 1 vs 4
#                     threads; GPU pulls repacked data from pinned RAM; GPU does the repack; transfer-only ceiling),
#                     all checked to put the same bytes in VRAM; then again after reading the 9B GGUF (page-cache pressure)
# STAGES="ref serve serve2 load" picks stages (default all).
#   3. SERVE2 (~4 min) token-by-token prompts (BONSAI_PREFILL=0), weights repacked by the CPU (BONSAI_GPU_REPACK=0, the old path),
#                     ctx 1024, one checkpoint: A/B again + E checkpoint restore (state parity after a restore)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
[ -f "$MODEL" ] || { echo "no 27B PTQ1_0 GGUF found; set MODEL=..."; exit 1; }
OUT=${OUT:-$HOME/k4/out/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
ts() { date -u +%H:%M:%S; }
echo "[$(ts)] run_serve27: $(cd "$HERE" && git rev-parse --short HEAD 2>/dev/null)"; echo "model: $MODEL"; echo "out: $OUT"
nvidia-smi --query-gpu=name,memory.used,memory.total,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader
. "$HERE/gpu_wait.sh"; gpu_wait
START=$(date +%s)
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true; }
if [ -z "$NIGHT" ]; then   # NIGHT=1: run_night.sh already built this checkout
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || exit 1
fi
vmon() { ( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > "$OUT/vram_$1.txt" 2>/dev/null & VPID=$!; }
vpeak() { kill $VPID 2>/dev/null; echo "peak VRAM (nvidia-smi, MiB): $(sort -n "$OUT/vram_$1.txt" | tail -1) of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)"; }

STAGES=${STAGES:-"ref serve serve2 load"}
echo; [[ " $STAGES " == *" ref "* ]] && echo "===== [$(ts)] 1. REF: bonsai_pascal 48 greedy tokens ====="
if [[ " $STAGES " == *" ref "* ]]; then
TOKS=$(cd "$HERE" && python3 -c 'import sys, serve, serve27_check as c; t = serve.Tokenizer(serve.gguf_meta(sys.argv[1])); print(",".join(map(str, t.encode(c.PROMPT, add_bos=False))))' "$MODEL")
[ -n "$TOKS" ] || { echo "tokenize failed"; exit 1; }
vmon ref
timeout 900 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" 48 1024 > "$OUT/ref.log" 2>&1; echo "bonsai_pascal exit $?"
vpeak ref
tr "\r" "\n" < "$OUT/ref.log" | grep -E 'uploaded in|upload:|RECONCILIATION|bonsai\]   |prompt|decode|FAIL|DIE|error|refus'
REF=$(grep generated: "$OUT/ref.log" | sed 's/.*generated: //' | tr ' ' ',')
[ -n "$REF" ] || echo "no reference ids (see $OUT/ref.log)"
xid
fi

if [[ " $STAGES " == *" serve "* ]]; then
echo; echo "===== [$(ts)] 2. SERVE: bonsai_serve PTQ1_0 defaults (one-slot state, fp16 KV, auto context) ====="
gpu_wait; vmon serve
timeout 1500 python3 "$HERE/serve27_check.py" "$MODEL" "$HERE/bonsai_kernels.cubin" --ref "$REF" --long ${LONG:-65536} \
    --log "$OUT/serve_engine.log" --json "$OUT/serve.json"; echo "serve27_check exit $?"
vpeak serve
grep -E 'DIE|error|refus|fault' "$OUT/serve_engine.log" | head -5
xid
fi

if [[ " $STAGES " == *" serve2 "* ]]; then
echo; echo "===== [$(ts)] 3. SERVE2: token-by-token prompts, fp32 KV, ctx 2048, 1 checkpoint ====="
gpu_wait; vmon serve2
BONSAI_GPU_REPACK=0 BONSAI_PREFILL=0 BONSAI_NCK=1 timeout 900 python3 "$HERE/serve27_check.py" "$MODEL" "$HERE/bonsai_kernels.cubin" --ctx 1024 \
    --ref "$REF" --ck --log "$OUT/serve2_engine.log" --json "$OUT/serve2.json"; echo "serve27_check exit $?"
vpeak serve2
grep -E 'DIE|error|refus|fault' "$OUT/serve2_engine.log" | head -5
xid
fi

if [[ " $STAGES " == *" load "* ]]; then
echo; echo "===== [$(ts)] 4. LOAD: 27B upload paths (load_bench) ====="
gcc -O2 -Wall -Wno-unused-function -o "$HERE/load_bench" "$HERE/load_bench.c" -lm || exit 1
gpu_wait; free -m | head -2
M9=${M9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
PRESSURE_PATHS=${PRESSURE_PATHS:-G,H,A4} PRESSURE_FILE=$([ -f "$M9" ] && echo "$M9") /usr/bin/time -v timeout 1200 "$HERE/load_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" ${LOAD_PATHS:-A4,G,H} 2> "$OUT/load_time.txt"
echo "load_bench exit $?"; grep -E 'Maximum resident|Elapsed' "$OUT/load_time.txt"; free -m | head -2
xid
fi
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; log $OUT/run.log"
