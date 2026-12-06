#!/bin/bash
# Batched prefill (prefill_kernels.cuh, BONSAI_PREFILL=T) on the 9B: one bundled run.
#  1. GEMM unit test: q2_bench on real 9B tensors (exact integer reference; 16/5/8 columns, add mode,
#     128-row variant) with per-call times next to the one-token GEMV
#  2. 37-token prompt: x after every layer at the last prompt token, prefill T = 8 / 16 vs token by
#     token (GPU only; the noise floor of this prompt is ~16%, see run_prefill_diag.sh)
#  3. 256-token prompts (a repetitive one and a varied one): TTFT and decode for token by token and
#     T = 8 / 16, with A/B variants (first delta kernel, GEMM with 2 / 4 row groups per CTA, prep CTAs
#     per chunk 1 / 2 / 4, GEMMs skipped = timing split only); 64 generated ids vs token by token
#  4. llama.cpp CUDA pp256 / pp512 on the same GGUF (llama-bench), if a build is found
#  3c. per-kernel GPU time of one 16-token pass (BONSAI_PF_PROFILE)
#  5. host overhead per token (decode, MTP): active time and CPU use, spin vs sleep-poll wait
# About 8 min. GPU only (no NumPy reference). Waits for a free GPU.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
ENG="$REPO/experiments/llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$REPO/hetero/results/stage1/$(date -u +%Y%m%dT%H%M%SZ)-prefill"; mkdir -p "$OUT"
FORCE=${FORCE:-}; . "$ENG/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_pascal" "$ENG/bonsai_pascal.c" -lm || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$ENG/q2_bench" "$ENG/q2_bench.c" -lm || exit 1
START=$(date +%s); FAIL=0
say() { echo "$*" | tee -a "$OUT/prefill.txt"; }
say "commit $(git -C "$REPO" log --oneline -1 | cut -c1-60); $(nvidia-smi --query-gpu=clocks.sm,clocks.mem,temperature.gpu --format=csv,noheader)"
say "== 1. GEMM unit test (9B tensors; times are per call)"
NO_COLS=1 REPS=20 timeout 300 "$ENG/q2_bench" "$MODEL" "$ENG/bonsai_kernels.cubin" blk.0.attn_qkv.weight blk.0.ssm_out.weight blk.0.ffn_gate.weight blk.0.ffn_down.weight blk.3.attn_q.weight \
  > "$OUT/gemm_bench.txt" 2>&1 || FAIL=1
grep -E '^blk|k_q2_r4|k_q2g|ALL OK|FAILED' "$OUT/gemm_bench.txt" | sed 's/(worst rel err [^)]*)//' | tee -a "$OUT/prefill.txt"
BASE="760,6511,314,9338,369"
P37=$(python3 -c "t='$BASE'.split(','); print(','.join((t*8)[:37]))")
PREP256=$(python3 -c "t='$BASE'.split(','); print(','.join((t*60)[:256]))")
PVAR256=$(python3 -c "import random; r=random.Random(7); print(','.join(str(r.randrange(300, 60000)) for _ in range(256)))")
say "== 2. per-layer x at the last of 37 prompt tokens vs token by token"
BONSAI_DUMP="$OUT/d_tok.bin" timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$P37" 1 > "$OUT/d_tok.log" 2>&1
# noise floor of this prompt, measured in this run: token by token with the original prep kernel (k_prep,
# BONSAI_PREP2=0) differs from the default only in float summation order; prefill must stay within it
BONSAI_PREP2=0 BONSAI_DUMP="$OUT/d_floor.bin" timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$P37" 1 > "$OUT/d_floor.log" 2>&1
for T in floor 8 16; do
  if [ $T = floor ]; then cp "$OUT/d_floor.bin" "$OUT/d_pf$T.bin"; cp "$OUT/d_floor.log" "$OUT/d_pf$T.log"
  else BONSAI_PREFILL=$T BONSAI_DUMP="$OUT/d_pf$T.bin" timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$P37" 1 > "$OUT/d_pf$T.log" 2>&1; fi
  python3 - "$OUT/d_tok.bin" "$OUT/d_pf$T.bin" "$([ $T = floor ] && echo floor || echo T=$T)" "${FLOOR:-1}" <<'PY' | tee -a "$OUT/prefill.txt"
import sys, os, numpy as np
if not all(os.path.exists(f) for f in sys.argv[1:3]): print(f"  {sys.argv[3]}: dump missing"); sys.exit(1)
a, b = (np.fromfile(f, np.uint32) for f in sys.argv[1:3])
D = int(a[1]); xa = a[4:].view(np.float32).reshape(-1, D); xb = b[4:].view(np.float32).reshape(-1, D)
r = [float(np.linalg.norm(xa[i] - xb[i]) / (np.linalg.norm(xa[i]) + 1e-30)) for i in range(min(len(xa), len(xb)))]
if sys.argv[3] == "floor":   # BONSAI_PREP2=0 vs default, both token by token: prints the limit for the others
    print(f"  noise floor (token by token, k_prep vs k_prep2): worst {100 * max(r):.2f}% (layer {int(np.argmax(r)) - 1})")
    open(os.path.join(os.path.dirname(sys.argv[1]), "floor.txt"), "w").write(str(max(max(r), 0.02)))
    sys.exit(0)
lim = float(sys.argv[4])
ok = len(xa) == len(xb) and np.all(np.isfinite(xb)) and max(r) <= lim
print(f"  {sys.argv[3]}: {len(r)} vectors, worst {100 * max(r):.2f}% (layer {int(np.argmax(r)) - 1}) -> {'OK' if ok else 'BAD'} (limit = noise floor {100 * lim:.2f}%)")
sys.exit(0 if ok else 1)
PY
  [ $? = 0 ] || FAIL=1
  [ $T = floor ] && FLOOR=$(cat "$OUT/floor.txt" 2>/dev/null || echo 0.08)
  say "    $(grep -ho 'argmax [0-9]*' "$OUT/d_tok.log" "$OUT/d_pf$T.log" | tr '\n' ' ')"
done
rm -f "$OUT"/d_*.bin
for PN in rep var; do
  [ $PN = rep ] && P=$PREP256 || P=$PVAR256
  say "== 3$([ $PN = rep ] && echo a || echo b). 256-token $([ $PN = rep ] && echo repetitive || echo varied) prompt; median of runs 2-3"
  CFGS="tok pf8 pf16 pf16_delta1 pf16_w1 pf16_w2 pf16_g8 pf16_nogemm"; [ $PN = var ] && CFGS="tok pf16 pf16_delta1 pf16_w1"
  for cfg in $CFGS; do
    case $cfg in tok) E="BONSAI_PREFILL=0";; pf8) E="BONSAI_PREFILL=8";; pf16) E="BONSAI_PREFILL=16";;
      pf16_delta1) E="BONSAI_PREFILL=16 BONSAI_PF_DELTA1=1";; pf16_w1) E="BONSAI_PREFILL=16 BONSAI_PF_WR=1";; pf16_w2) E="BONSAI_PREFILL=16 BONSAI_PF_WR=2";;
      pf16_g8) E="BONSAI_PREFILL=16 BONSAI_PF_PREP_G=8";;
      pf16_nogemm) E="BONSAI_PREFILL=16 BONSAI_PF_NOGEMM=1";; esac
    log="$OUT/${PN}_$cfg.log"
    env $E BONSAI_REPEAT=3 timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$P" 64 1024 > "$log" 2>&1; rc=$?
    ttft=$(grep -oP 'run [23]: prompt 256 tokens: \K[0-9.]+' "$log" | sort -n | head -1)
    dec=$(grep -oP 'run [23]: decode .*?\(\K[0-9.]+(?= tok/s)' "$log" | sort -n | head -1)
    ids=$(grep 'generated:' "$log" | tail -1 | sed 's/.*generated: //')
    [ $cfg = tok ] && TOKIDS=$ids
    [ $cfg = tok ] && [ $PN = rep ] && REPIDS=$ids
    same="-"; if [[ $cfg != tok && $cfg != *nogemm* ]]; then [ -n "$ids" ] && [ "$ids" = "$TOKIDS" ] && same="identical" || { same="DIFFER from generated token $(python3 -c "import sys; a=sys.argv[1].split(','); b=sys.argv[2].split(','); print(next((i for i in range(min(len(a),len(b))) if a[i]!=b[i]), min(len(a),len(b))))" "$ids" "$TOKIDS")"; FAIL=1; }; fi
    [ $rc = 0 ] || FAIL=1
    printf '  %-12s exit %s  TTFT %8s ms  (%6s tok/s)  decode %6s tok/s  ids vs token-by-token: %s\n' "$cfg" "$rc" "${ttft:-?}" \
      "$( [ -n "$ttft" ] && python3 -c "print(f'{256000/$ttft:.1f}')" )" "${dec:-?}" "$same" | tee -a "$OUT/prefill.txt"
  done
done
say "== 3c. GPU time per kernel in one 16-token prefill pass (timestamps between launches)"
BONSAI_PREFILL=16 BONSAI_PF_PROFILE=1 timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$PREP256" 4 1024 > "$OUT/pf_profile.log" 2>&1 || FAIL=1
grep 'PF profile' "$OUT/pf_profile.log" | sed 's/.*PF profile: /  /' | tee -a "$OUT/prefill.txt"
say "== 5. host (CPU) side per token: time not spent waiting on the GPU, and CPU use; spin wait vs NVP_WAIT_US=50 sleep-poll"
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
for W in 0 50; do
  log="$OUT/host_pf16_w$W.log"
  NVP_WAIT_US=$W BONSAI_PREFILL=16 BONSAI_REPEAT=3 timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$PREP256" 64 1024 > "$log" 2>&1 || FAIL=1
  say "  pf16 wait=$W: $(grep 'run 3: host' "$log" | sed 's/.*host: //')"
  say "      $(grep -E 'run 3: (prompt|decode)' "$log" | sed 's/.*run 3: //' | tr '\n' ' ')"
  [ "$(grep 'generated:' "$log" | tail -1 | sed 's/.*generated: //')" = "$REPIDS" ] || { say "      ids DIFFER"; FAIL=1; }
  if [ -f "$MTP" ]; then
    log="$OUT/host_mtp_w$W.log"
    NVP_WAIT_US=$W BONSAI_MTP="$MTP" BONSAI_ND=2 BONSAI_REPEAT=3 timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$PREP256" 64 1024 > "$log" 2>&1 || FAIL=1
    say "  MTP ND=2 wait=$W: $(grep 'MTP host' "$log" | tail -1 | sed 's/.*MTP host: //')"
    say "      $(grep -iE 'tok/s' "$log" | tail -1)"
  fi
done
say "== 4. llama.cpp CUDA (same GGUF)"
# CUDA builds only (a CPU-only build such as e2-tools would run the 9B on the CPU: slow and hot)
BENCH=""; for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do
  [ -x "$d/llama-bench" ] || continue
  { ls "$d"/libggml-cuda.so* "$d"/../lib/libggml-cuda.so* >/dev/null 2>&1 || ldd "$d/llama-bench" 2>/dev/null | grep -q 'libcuda\|ggml-cuda'; } && { BENCH="$d/llama-bench"; break; }
done
if [ -n "$BENCH" ]; then
  say "  $BENCH"; timeout -k 10 300 "$BENCH" -m "$MODEL" -ngl 99 -p 256,512 -n 0 -r 3 2>/dev/null | grep -E 'pp256|pp512' | tee -a "$OUT/prefill.txt"
else say "  llama-bench not found (GPU_AUDIT.md: pp256 163.7 tok/s = 1.56 s)"; fi
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -5 | tee -a "$OUT/prefill.txt"
say "results in $OUT"
[ $FAIL = 0 ] && say "PREFILL RUN OK" || { say "PREFILL RUN HAD FAILURES (see above)"; exit 1; }
