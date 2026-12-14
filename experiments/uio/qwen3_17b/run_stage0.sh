#!/bin/bash
# UIO full-weight benchmark, stage 0: Qwen3-1.7B (instruct, unmodified BF16 weights) on stock llama.cpp, the independent
# reference. ~15-25 min incl. the 3.4 GB download (once). No sudo; nothing persists on the GPU.
#   0  download Qwen3-1.7B-BF16.gguf (unsloth's conversion; verified in the cloud 2026-12-13 to hold the official
#      Qwen/Qwen3-1.7B safetensors bit for bit: verify_weights.py, 310/310 tensors) and check its sha256
#   1  F16 copy with llama-quantize (LOSSY: 226,844 of 1.72 B weights change; only used if BF16 does not run, and to
#      measure what F16 changes)
#   2  llama-bench, all layers on the GPU: pp512 / tg128, flash attention off and on, BF16 and F16; VRAM
#   3  llama-batched-bench: 1 / 4 / 8 sequences x (512 prompt + 128 generated), private prompts vs one shared prompt
#      (-pps: llama.cpp's own shared-prefix path = the baseline our shared prefill must beat)
#   4  context: pp 2048 / 4096 / 8192 single sequence (does 8K fit, prompt speed vs length)
#   5  greedy ids: 3 fixed chat prompts x 128 tokens, BF16 and F16 (exact agreement F16 vs BF16 = what F16 costs)
# Env: MODELDIR (~/1060/models/qwen3-1.7b), LLAMA_BIN (dir with llama-bench etc.; default: the first stock build found).
# Log + files: ~/uio-runs/stage0-<UTC>/ ; ends with SUMMARY lines.
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODELDIR=${MODELDIR:-$HOME/1060/models/qwen3-1.7b}
OUT=${OUT:-$HOME/uio-runs/stage0-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT" "$MODELDIR"
exec > >(tee "$OUT/run.log") 2>&1
echo "== run_stage0.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
BF=$MODELDIR/Qwen3-1.7B-BF16.gguf; F16=$MODELDIR/Qwen3-1.7B-F16.gguf
SHA=3412cc86f04dd7b49cb5fe05249690a95d643ee0f1f980cd5e777a8f40eb37f9
# stock llama.cpp first (any build dir without "prism"/"fork"/"k1" in its path), then anything
tool() {
  for d in ${LLAMA_BIN:-} $(ls -d $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin 2>/dev/null | grep -viE "prism|fork|k1|pascal") \
           $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
BENCH=$(tool llama-bench); BATCHED=$(tool llama-batched-bench); QUANT=$(tool llama-quantize); COMPL=$(tool llama-completion); CLI=$(tool llama-cli)
GEN=${COMPL:-$CLI}
echo "llama-bench: $BENCH"; echo "batched: $BATCHED | quantize: $QUANT | generate: $GEN"
[ -n "$BENCH" ] && "$BENCH" --version 2>&1 | head -2
FAILS=0
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.total,clocks.max.sm,clocks.max.mem,power.limit --format=csv
. "$HERE/../../llmasm/bonsai/gpu_wait.sh" 2>/dev/null && gpu_wait

echo "== 0. model"
if [ ! -f "$BF" ]; then
  curl -L --fail --retry 3 -o "$BF.part" https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-BF16.gguf && mv "$BF.part" "$BF" || { echo "RESULT: FAIL (download)"; exit 1; }
fi
got=$(sha256sum "$BF" | cut -d' ' -f1)
if [ "$got" != "$SHA" ]; then echo "RESULT: FAIL (sha256 $got != $SHA)"; exit 1; fi
echo "  sha256 ok ($SHA = verified copy of the official BF16 weights)"

echo "== 1. F16 copy (lossy, labelled)"
if [ ! -f "$F16" ] && [ -n "$QUANT" ]; then "$QUANT" "$BF" "$F16" F16 2>&1 | tail -3; fi
ls -la "$BF" "$F16" 2>/dev/null

smi_peak() { local p=0; while kill -0 $1 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${u:-0}" -gt $p ] && p=$u; sleep 0.5; done; echo $p; }
echo "== 2. llama-bench pp512 / tg128, -ngl 99"
for M in "$BF" "$F16"; do
  [ -f "$M" ] || continue
  for fa in 0 1; do
    tag="$(basename "$M" .gguf) fa$fa"
    "$BENCH" -m "$M" -ngl 99 -fa $fa -p 512 -n 128 -r 3 -o md > "$OUT/bench_$(basename "$M" .gguf)_fa$fa.md" 2>"$OUT/bench_err.txt" & pid=$!
    peak=$(smi_peak $pid); wait $pid; rc=$?
    if [ $rc != 0 ]; then echo "  $tag: FAILED rc $rc: $(grep -iE 'error|unsupported|abort' "$OUT/bench_err.txt" | head -2)"; [ "$M" = "$BF" ] && echo "  (BF16 not usable on this build/GPU: the F16 copy is the fallback reference)"; continue; fi
    grep -E "pp512|tg128" "$OUT/bench_$(basename "$M" .gguf)_fa$fa.md" | sed "s/^/  $tag: /"; echo "  $tag: peak VRAM used $peak MiB"
  done
done

echo "== 3. llama-batched-bench: 1/4/8 sequences, 512 prompt + 128 generated; private vs shared prompt (-pps)"
REFM=$BF; grep -q "pp512" "$OUT"/bench_Qwen3-1.7B-BF16_fa1.md 2>/dev/null || REFM=$F16
if [ -n "$BATCHED" ]; then
  for pps in "" "-pps"; do
    echo "  -- ${pps:-private prompts}"
    "$BATCHED" -m "$REFM" -ngl 99 -fa 1 -c 8192 -b 2048 -ub 512 -npp 512 -ntg 128 -npl 1,4,8 $pps 2>&1 | grep -E "^\|" | sed 's/^/  /' || { echo "  FAILED"; FAILS=$((FAILS+1)); }
  done
else echo "  (no llama-batched-bench in this build: skipped)"; fi

echo "== 4. context: single sequence pp 2048 / 4096 / 8192 (+ tg32 at that depth if this build has -d)"
for p in 2048 4096 8192; do
  "$BENCH" -m "$REFM" -ngl 99 -fa 1 -p $p -n 0 -r 1 -o md 2>&1 | grep -E "pp$p" | sed 's/^/  /' || echo "  pp$p FAILED (does not fit?)"
  "$BENCH" -m "$REFM" -ngl 99 -fa 1 -p 0 -n 32 -d $p -r 1 -o md 2>/dev/null | grep -E "tg32" | sed "s/^/  depth $p: /"
done

echo "== 5. greedy ids, 3 prompts x 128 tokens, BF16 vs F16"
P=("Explain in three sentences why the sky is blue." "Write a Python function that returns the n-th Fibonacci number, with a docstring." "List four differences between a list and a tuple in Python.")
if [ -n "$GEN" ]; then
  for M in "$BF" "$F16"; do
    [ -f "$M" ] || continue
    for i in 0 1 2; do
      timeout 300 "$GEN" -m "$M" -ngl 99 -fa on --temp 0 --top-k 1 --seed 1 -n 128 -no-cnv -p "<|im_start|>user
${P[$i]} /no_think<|im_end|>
<|im_start|>assistant
" 2>/dev/null > "$OUT/greedy_$(basename "$M" .gguf)_$i.txt" || timeout 300 "$GEN" -m "$M" -ngl 99 --temp 0 --top-k 1 --seed 1 -n 128 -p "${P[$i]}" 2>/dev/null > "$OUT/greedy_$(basename "$M" .gguf)_$i.txt"
    done
  done
  for i in 0 1 2; do
    a="$OUT/greedy_Qwen3-1.7B-BF16_$i.txt"; b="$OUT/greedy_Qwen3-1.7B-F16_$i.txt"
    [ -s "$a" ] && [ -s "$b" ] && { cmp -s "$a" "$b" && echo "  prompt $i: F16 text identical to BF16" || echo "  prompt $i: F16 text DIFFERS from BF16 at byte $(cmp "$a" "$b" | awk '{print $5}' | tr -d ,)"; }
    [ -s "$a" ] && head -c 300 "$a" | tr '\n' ' ' | sed 's/^/  BF16: /'; echo
  done
else echo "  (no llama-completion / llama-cli: skipped)"; fi

echo "== SUMMARY stage 0 ($(date -u +%FT%TZ))"
for f in "$OUT"/bench_*.md; do grep -E "pp512|tg128" "$f" | awk -F'|' -v n="$(basename "$f" .md)" '{gsub(/ +/," "); print "  " n ":" $(NF-2) $(NF-1)}'; done
echo "RESULT: $([ $FAILS = 0 ] && echo DONE || echo PARTIAL) (files in $OUT)"
