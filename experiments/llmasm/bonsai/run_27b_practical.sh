#!/bin/bash
# "Make the 27B practical" bundle (thread 2026-12-06, branch claude/project-thread-o1hwaf). One run, ~25-30 min,
# no sudo, needs the GPU to itself. Output: ~/k3/out/<UTC>/run.log (+ files beside it).
#   1. GEMM  (~2 min)   ptq1_bench: the new PTQ1_0 prefill GEMM k_ptq1g* vs an exact CPU reference on real 27B
#                       tensors (T = 16 and 5 columns, all 5 variants) + GB/s; the decode GEMV re-checked too
#   2. ENGINE (~8 min)  bonsai_pascal on a ~220-token prompt, twice: NEW = defaults (batched prefill T=16, light
#                       upload) then OLD = BONSAI_PREFILL=0 BONSAI_LIGHT_UPLOAD=0 (token by token, plain mmap).
#                       Generated ids compared (exact / first difference), prompt time, decode tok/s, upload time,
#                       host RSS, the VRAM ledger. NEW runs first (colder page cache), so its upload time is not
#                       flattered by the cache.
#   3. MTP   (~12 min)  fetch ONLY Qwen3.5-27B's mtp.* tensors (~0.9 GB, HTTP range reads; user OK 19:25Z),
#                       graft them onto the Bonsai-27B GGUF (Q8_0), then the PrismML fork's llama-server with
#                       --spec-type draft-mtp, n-max 1 and 2, 4 greedy prompts: draft acceptance. SKIP_MTP=1 skips.
# 0. STATS (~2 min, CPU) trit_stats.py: share of -1/0/+1 and entropy bounds (user idea: entropy-coded weights).
# 2b. NINE (~4 min) 9B light upload: bonsai_pascal ids + RSS light on/off, bonsai_serve(+MTP) RSS on/off.
# STAGES="stats gemm engine nine mtp" picks stages.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
STAGES=${STAGES:-"gemm engine mtp"}; [ -n "$SKIP_MTP" ] && STAGES=${STAGES/mtp/}
MODEL=${MODEL:-$(ls $HOME/1060/models/*27B*PTQ1_0*.gguf 2>/dev/null | grep -v -i mtp | head -1)}
[ -f "$MODEL" ] || { echo "no 27B PTQ1_0 GGUF found; set MODEL=..."; exit 1; }
FORK=${FORK:-$(ls -d $HOME/1060/backends/builds/prism-d7b289683-k1/build/bin $HOME/1060/backends/builds/prism-d7b289683-k1/bin $HOME/1060/backends/builds/prism-d7b289683/build/bin $HOME/1060/backends/builds/prism-d7b289683/bin 2>/dev/null | head -1)}
OUT=${OUT:-$HOME/k3/out/$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
ts() { date -u +%H:%M:%S; }
echo "[$(ts)] run_27b_practical: $(cd "$HERE" && git rev-parse --short HEAD 2>/dev/null) stages: $STAGES"
echo "model: $MODEL"; echo "fork: ${FORK:-not found}"; echo "out: $OUT"
nvidia-smi --query-gpu=name,memory.used,memory.total,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader
free -m | head -2
. "$HERE/gpu_wait.sh"; gpu_wait
START=$(date +%s)
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -10 || true; }

if [[ " $STAGES " == *" stats "* ]]; then
  echo; echo "===== [$(ts)] 0. trit statistics: could entropy coding beat PTQ1_0's packing? (CPU, 2 threads) ====="
  OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 nice -n 10 timeout 900 python3 "$HERE/trit_stats.py" "$MODEL"; echo "trit_stats exit $?"
fi

if [[ " $STAGES " == *" gemm "* ]]; then
  echo; echo "===== [$(ts)] 1. PTQ1_0 GEMM unit test + GB/s ====="
  gcc -O2 -Wall -Wno-unused-function -o "$HERE/ptq1_bench" "$HERE/ptq1_bench.c" -lm || exit 1
  REPS=${REPS:-30} timeout 900 "$HERE/ptq1_bench" "$MODEL" "$HERE/bonsai_kernels.cubin" blk.0.attn_qkv.weight blk.0.ssm_out.weight \
      blk.0.ffn_gate.weight blk.0.ffn_down.weight blk.3.attn_q.weight blk.3.attn_output.weight; echo "ptq1_bench exit $?"
  xid
fi

if [[ " $STAGES " == *" engine "* ]]; then
  echo; echo "===== [$(ts)] 2. engine: batched prefill + light upload (NEW) vs token by token + plain mmap (OLD) ====="
  gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
  PROMPT=${PROMPT:-"The history of the printing press is a story about how ideas spread. Before Gutenberg, books in Europe were copied by hand, mostly in monasteries, and a single Bible could take a scribe more than a year. Around 1440, Johannes Gutenberg combined several existing technologies: a screw press adapted from wine and olive presses, oil-based ink, and above all movable metal type cast from an alloy of lead, tin and antimony. The result was not only faster printing but also standardised text, which mattered for scholarship, law and religion. Within fifty years printing shops had appeared in more than two hundred European cities, and millions of books were in circulation. Historians still argue about how much the press caused the Reformation, the Scientific Revolution and the rise of literacy, and how much it merely accelerated changes that were already under way. Summarise the main argument of this passage in three sentences, then give one counter-argument."}
  # serve.py's own GGUF tokenizer (the laptop's fork builds have no llama-tokenize)
  TOKS=$(cd "$HERE" && python3 -c 'import sys, serve; t = serve.Tokenizer(serve.gguf_meta(sys.argv[1])); print(",".join(map(str, t.encode(sys.argv[2], add_bos=False))))' "$MODEL" "$PROMPT")
  [ -n "$TOKS" ] || { echo "tokenize failed"; exit 1; }
  echo "prompt: $(echo "$TOKS" | tr ',' '\n' | wc -l) tokens"
  NGEN=${NGEN:-48}
  for V in NEW OLD; do
    gpu_wait
    ENVV=""; [ $V = OLD ] && ENVV="BONSAI_PREFILL=0 BONSAI_LIGHT_UPLOAD=0"
    echo "--- [$(ts)] $V ${ENVV:-(defaults)}"
    ( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done ) > "$OUT/vram_$V.txt" 2>/dev/null & VPID=$!
    env $ENVV /usr/bin/time -v timeout 1200 "$HERE/bonsai_pascal" "$MODEL" "$HERE/bonsai_kernels.cubin" "$TOKS" "$NGEN" 1024 > "$OUT/engine_$V.log" 2> "$OUT/time_$V.txt"
    ERC=$?; kill $VPID 2>/dev/null
    tr "\r" "\n" < "$OUT/engine_$V.log" | grep -E 'uploaded in|upload:|arena plan|vram|VRAM|bonsai\]   |kv cache|prefill pass|prompt|decode|generated|FAIL|DIE|error|refus|local memory'
    echo "peak VRAM (nvidia-smi, MiB): $(sort -n "$OUT/vram_$V.txt" | tail -1) of $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits)"
    grep -E 'Maximum resident|Elapsed' "$OUT/time_$V.txt"
    [ $ERC = 0 ] || { echo "engine $V failed (exit $ERC; 124 = timeout)"; tail -5 "$OUT/engine_$V.log"; xid; }
  done
  A=$(grep generated: "$OUT/engine_NEW.log" | sed 's/.*generated: //'); B=$(grep generated: "$OUT/engine_OLD.log" | sed 's/.*generated: //')
  python3 - "$A" "$B" <<'PY'
import sys
a = [x for x in sys.argv[1].replace(' ', ',').split(',') if x]; b = [x for x in sys.argv[2].replace(' ', ',').split(',') if x]
if not a or not b: print("IDS: missing output (see above)"); sys.exit()
d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
print(f"IDS NEW vs OLD: {'IDENTICAL' if d is None and len(a) == len(b) else f'first difference at generated token {d}'} ({len(a)} / {len(b)} tokens)")
PY
  [ -n "$A" ] && { echo "=== NEW text ==="; python3 "$HERE/../pascal/detok.py" "$MODEL" "$A" | head -c 600; echo; }
  xid
fi

if [[ " $STAGES " == *" nine "* ]]; then
  echo; echo "===== [$(ts)] 2b. 9B light upload (user OK 21:02Z): RSS and ids, light on vs off ====="
  M9=${M9:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}; MTP9=${MTP9:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
  gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_pascal" "$HERE/bonsai_pascal.c" -lm || exit 1
  gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || exit 1
  T9=$(cd "$HERE" && python3 -c 'import sys, serve; t = serve.Tokenizer(serve.gguf_meta(sys.argv[1])); print(",".join(map(str, t.encode(sys.argv[2], add_bos=False))))' "$M9" "Write a short story about a lighthouse keeper who finds a message in a bottle. Keep it under two hundred words.")
  for LU in 1 0; do
    gpu_wait
    BONSAI_LIGHT_UPLOAD=$LU /usr/bin/time -v timeout 600 "$HERE/bonsai_pascal" "$M9" "$HERE/bonsai_kernels.cubin" "$T9" 64 1024 > "$OUT/nine_$LU.log" 2> "$OUT/nine_time_$LU.txt"
    echo "--- bonsai_pascal 9B light=$LU (exit $?): $(grep -E 'light upload|weights uploaded' "$OUT/nine_$LU.log" | tr '\n' ' ') $(grep 'Maximum resident' "$OUT/nine_time_$LU.txt" | sed 's/^\s*//')"
    grep -E 'decode' "$OUT/nine_$LU.log" | tail -1
    gpu_wait
    echo QUIT | BONSAI_LIGHT_UPLOAD=$LU BONSAI_MTP="$MTP9" /usr/bin/time -v timeout 600 "$HERE/bonsai_serve" "$M9" "$HERE/bonsai_kernels.cubin" 32768 > "$OUT/nine_serve_$LU.log" 2> "$OUT/nine_serve_time_$LU.txt"
    echo "--- bonsai_serve 9B+MTP light=$LU (exit $?): $(grep -E 'weights uploaded' "$OUT/nine_serve_$LU.log" "$OUT/nine_serve_time_$LU.txt" | head -1 | sed 's/.*\[serve\]//') $(grep 'Maximum resident' "$OUT/nine_serve_time_$LU.txt" | sed 's/^\s*//')"
  done
  A=$(grep generated: "$OUT/nine_1.log" | sed 's/.*generated: //'); B=$(grep generated: "$OUT/nine_0.log" | sed 's/.*generated: //')
  [ -n "$A" ] && [ "$A" = "$B" ] && echo "9B IDS light on vs off: IDENTICAL (64 tokens)" || echo "9B IDS light on vs off: DIFFER or missing"
  xid
fi

if [[ " $STAGES " == *" mtp "* ]]; then
  echo; echo "===== [$(ts)] 3. MTP graft: fetch Qwen3.5-27B mtp.* only, graft, fork acceptance ====="
  MTPDIR=${MTPDIR:-$HOME/1060/models/qwen35-27b-mtp}
  GRAFT=${GRAFT:-$HOME/1060/models/Ternary-Bonsai-2-27B-PTQ1_0-MTPgraft-Q8_0.gguf}
  python3 "$HERE/mtp27/fetch_mtp.py" "$MTPDIR" || { echo "MTP fetch failed"; exit 1; }
  if [ ! -f "$GRAFT" ]; then
    REF9=$(ls $HOME/1060/models/*9B*MTP*.gguf 2>/dev/null | head -1)
    python3 "$HERE/mtp27/graft_gguf.py" "$MODEL" "$MTPDIR/mtp.safetensors" "$GRAFT" --ref "$MTPDIR/trunk_ref.safetensors" ${REF9:+--ref9b "$REF9"} || { echo "graft failed"; exit 1; }
  else   # first run (9892d3a) chose the norm convention from a weak mean check: redo just the norms from the trunk reference
    echo "graft exists: $GRAFT; checking its MTP norms against the checkpoint's own trunk norms"
    python3 "$HERE/mtp27/graft_gguf.py" "$MODEL" "$MTPDIR/mtp.safetensors" "$GRAFT" --ref "$MTPDIR/trunk_ref.safetensors" --fix-norms || { echo "norm fix failed"; exit 1; }
  fi
  # first run: -ngl 60 -c 4096 left no room for the 160 MiB compute buffer. Acceptance does not depend on speed:
  # fewer GPU layers (the MTP layer stays on the CPU) and small batches.
  NGL=${NGL:-54}
  for N in ${MTP_N:-1 2}; do
    gpu_wait
    echo "--- [$(ts)] fork llama-server -ngl $NGL --spec-type draft-mtp --spec-draft-n-max $N"
    GGML_NO_BACKTRACE=1 "$FORK/llama-server" -m "$GRAFT" -ngl $NGL -fa 1 -np 1 -c 2048 -b 256 -ub 64 --port 8191 --host 127.0.0.1 \
        --spec-type draft-mtp --spec-draft-n-max $N > "$OUT/server_mtp$N.log" 2>&1 & SPID=$!
    ok=0; for i in $(seq 1 600); do curl -sf http://127.0.0.1:8191/health >/dev/null && { ok=1; break; }; kill -0 $SPID 2>/dev/null || break; sleep 1; done
    if [ $ok = 1 ]; then python3 "$HERE/mtp27/accept.py" --port 8191 --label "n$N" --out "$OUT/mtp_runs.jsonl" --max-tokens ${MTP_TOKENS:-128}
    else echo "server did not come up:"; grep -i -E "error|mtp|nextn|draft|spec|fail" "$OUT/server_mtp$N.log" | tail -15; fi
    kill $SPID 2>/dev/null; wait $SPID 2>/dev/null
    grep -i -E "nextn|mtp|draft" "$OUT/server_mtp$N.log" | head -8
  done
  xid
fi
echo; echo "[$(ts)] done in $(( ($(date +%s) - START) / 60 )) min; log $OUT/run.log"
