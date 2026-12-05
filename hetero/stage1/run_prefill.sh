#!/bin/bash
# Batched prefill (prefill_kernels.cuh, BONSAI_PREFILL=T) on the 9B, against the token-by-token path.
#  1. GEMM unit test: q2_bench on real 9B tensors (exact integer reference, 16/5/8 columns, add mode)
#  2. 37-token prompt: x after the embedding and after every layer at the last prompt token, prefill
#     (T=16: two full passes + a 4-token tail) vs token by token, both on the GPU (no NumPy, light CPU)
#  3. 256-token prompt: TTFT and decode tok/s, T = 8 and 16 vs token by token (3 in-process runs each,
#     median), and the 64 generated ids compared with the token-by-token run
# About 4 min. GPU must be free (waits for it).
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
ENG="$REPO/experiments/llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$REPO/hetero/results/stage1/$(date -u +%Y%m%dT%H%M%SZ)-prefill"; mkdir -p "$OUT"
FORCE=${FORCE:-}; . "$ENG/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_pascal" "$ENG/bonsai_pascal.c" -lm || exit 1
gcc -O2 -Wall -Wno-unused-function -o "$ENG/q2_bench" "$ENG/q2_bench.c" -lm || exit 1
START=$(date +%s)
echo "== 1. GEMM unit test (9B tensors)" | tee "$OUT/prefill.txt"
NO_COLS=1 REPS=20 timeout 300 "$ENG/q2_bench" "$MODEL" "$ENG/bonsai_kernels.cubin" blk.0.attn_qkv.weight blk.0.ssm_out.weight blk.0.ffn_gate.weight blk.0.ffn_down.weight blk.3.attn_q.weight \
  > "$OUT/gemm_bench.txt" 2>&1; GRC=$?
grep -E '^blk|k_q2_r4|k_q2g|ALL OK|FAILED' "$OUT/gemm_bench.txt" | tee -a "$OUT/prefill.txt"
[ $GRC = 0 ] || { echo "GEMM unit test failed: stopping"; exit 1; }
BASE="760,6511,314,9338,369"
P37=$(python3 -c "t='$BASE'.split(','); print(','.join((t*8)[:37]))")
P256=$(python3 -c "t='$BASE'.split(','); print(','.join((t*60)[:256]))")
echo "== 2. per-layer x at the last of 37 prompt tokens: prefill T=16 vs token by token" | tee -a "$OUT/prefill.txt"
BONSAI_DUMP="$OUT/dump_tok.bin" timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$P37" 1 > "$OUT/dump_tok.log" 2>&1
BONSAI_PREFILL=16 BONSAI_DUMP="$OUT/dump_pf16.bin" timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$P37" 1 > "$OUT/dump_pf16.log" 2>&1
grep -h 'argmax' "$OUT/dump_tok.log" "$OUT/dump_pf16.log" | tee -a "$OUT/prefill.txt"
python3 - "$OUT/dump_tok.bin" "$OUT/dump_pf16.bin" <<'PY' | tee -a "$OUT/prefill.txt"
import sys, numpy as np
a, b = (np.fromfile(f, np.uint32) for f in sys.argv[1:3])
D = int(a[1]); xa = a[4:].view(np.float32).reshape(-1, D); xb = b[4:].view(np.float32).reshape(-1, D)
n = min(len(xa), len(xb)); worst = 0.0
for i in range(n):
    r = float(np.linalg.norm(xa[i] - xb[i]) / (np.linalg.norm(xa[i]) + 1e-30)); worst = max(worst, r)
    if i in (0, 1, n // 2, n - 1) or r > 0.01: print(f"  {'embedding' if i == 0 else f'layer {i - 1:2d}'}: rel diff {100 * r:.4f}%")
ok = n == len(xa) == len(xb) and np.all(np.isfinite(xb)) and worst < 0.01
print(f"  {n} vectors, worst rel diff {100 * worst:.4f}% -> {'OK' if ok else 'DIFFERENT'} (threshold 1%; the int8 activations are re-rounded, so not bit-exact)")
PY
rm -f "$OUT"/dump_*.bin
echo "== 3. 256-token prompt: TTFT and decode, 3 runs each (run 1 = warm-up)" | tee -a "$OUT/prefill.txt"
for cfg in tok pf8 pf16; do
  case $cfg in tok) E="";; pf8) E="BONSAI_PREFILL=8";; pf16) E="BONSAI_PREFILL=16";; esac
  env $E BONSAI_REPEAT=3 timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$P256" 64 1024 > "$OUT/run_$cfg.log" 2>&1
  echo "  $cfg (exit $?):" | tee -a "$OUT/prefill.txt"
  grep -E 'prefill pass|run [23]: (prompt|decode)' "$OUT/run_$cfg.log" | sed 's/^/    /' | tee -a "$OUT/prefill.txt"
  grep 'generated:' "$OUT/run_$cfg.log" | tail -1 | sed 's/.*generated: //' > "$OUT/ids_$cfg.txt"
done
for cfg in pf8 pf16; do
  python3 - "$OUT/ids_tok.txt" "$OUT/ids_$cfg.txt" "$cfg" <<'PY' | tee -a "$OUT/prefill.txt"
import sys
a = open(sys.argv[1]).read().strip().split(","); b = open(sys.argv[2]).read().strip().split(",")
i = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), None)
print(f"  {sys.argv[3]}: " + (f"64 generated ids identical to token by token" if i is None and len(a) == len(b) and a[0] else f"ids differ from position {i} (len {len(a)} vs {len(b)})"))
PY
done
echo "  llama.cpp CUDA pp256 on this laptop (GPU_AUDIT.md): 163.7 tok/s = 1.56 s" | tee -a "$OUT/prefill.txt"
journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -5
echo "results in $OUT"
