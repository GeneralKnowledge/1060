#!/bin/bash
# Where the 9B PTQ1_0 decode gap comes from (user review 2026-12-08 10:03Z: isolate the cost before any kernel rewrite).
#   M9Q2 / M9P (model paths)   OUT=dir   NGEN=128   ROUNDS=4   CONFIGS=q2,dyn,tel,s2k,tel_s2k,tel_s8k
# Sections (SUMMARY.md):
#   audit   ACTUAL occupancy per 9B tensor role as launched (occ_table.py: 256/128 threads + dynamic staging, grid waves),
#           plus the static cubin audit (registers / smem / spills)
#   kernel  the same 9B tensors (every role: DeltaNet qkv/gate/out, FFN gate/up/down, attention q/k/v/o, head),
#           packed PTQ1_0 (ptq1_bench: k_ptq1_r1..r8, k_ptq1d_*, k_ptq1v_*, 2-column c2) vs Q2_0 (q2_bench: k_q2_r*,
#           k_q2c1..c4): us and GB/s per tensor, per kernel, per column count; correctness checks included
#   e2e     bonsai_serve decode, one agent, no MTP: Q2_0 vs PTQ1_0 kernel choices, tok/s + per-kernel profile;
#           ROUNDS alternate the configuration order (forward, reversed) against clock/thermal drift
#   split   Q2_0 vs PTQ1_0 greedy ids with top-1/top-2 gaps: exact / near-tie / genuine (kept separate from speed)
# About 20-25 minutes. No sudo. Exit = number of failed steps.
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENG="$HERE/../llmasm/bonsai"
MD=${MD:-$HOME/1060/models}
FORCE=${FORCE:-}
M9Q2=${M9Q2:-$MD/Ternary-Bonsai-2-9B-Q2_0.gguf}
M9P=${M9P:-$MD/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
OUT=${OUT:-$HOME/littlebit-runs/cost-$(date -u +%Y%m%dT%H%M%SZ)}
NGEN=${NGEN:-128}; ROUNDS=${ROUNDS:-4}; CONFIGS=${CONFIGS:-q2,dyn,tel,s2k,tel_s2k,tel_s8k}
TENSORS="blk.0.attn_qkv.weight blk.0.attn_gate.weight blk.0.ssm_out.weight blk.0.ffn_gate.weight blk.0.ffn_up.weight
 blk.0.ffn_down.weight blk.3.attn_q.weight blk.3.attn_k.weight blk.3.attn_v.weight blk.3.attn_output.weight output.weight"
mkdir -p "$OUT"
FAILS=0
fail() { echo "FAIL: $*"; FAILS=$((FAILS + 1)); }
for f in "$M9Q2" "$M9P"; do [ -f "$f" ] || { echo "FAIL: missing $f (run run_ptq1_family.sh first for the repack)"; exit 99; }; done
. "$ENG/gpu_wait.sh"
cd "$ENG"
gcc -O2 -Wall -Wno-unused-function -o bonsai_serve bonsai_serve.c -lm -lpthread || { echo "FAIL: bonsai_serve build"; exit 99; }
gcc -O2 -Wall -Wno-unused-function -o ptq1_bench ptq1_bench.c -lm || { echo "FAIL: ptq1_bench build"; exit 99; }
gcc -O2 -Wall -Wno-unused-function -o q2_bench q2_bench.c -lm || { echo "FAIL: q2_bench build"; exit 99; }
S="$OUT/SUMMARY.md"
{ echo "# PTQ1_0 decode cost, 9B ($(date -u +%FT%TZ), $(git -C "$HERE" rev-parse --short HEAD))"; echo
  nvidia-smi --query-gpu=name,memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu --format=csv,noheader; echo; } > "$S"

echo "== audit =="
python3 kernel_audit.py bonsai_kernels.cubin --only '^k_(ptq1[dv]?_r|ptq1v?c2|q2c[1-4]_(set|r)|q2_r)' > "$OUT/audit.txt" 2>&1 || fail "kernel_audit"
# note: static figures at 128 threads; the PTQ1_0 mat-vecs launch 256 threads and k_ptq1d_* add dynamic staging
# sized to K (4*(nb*41+ceil(nb/32)*16+1) B: 5.3 KB at K=4096, 15.9 KB at K=12288)
# SASS instruction mix (static counts per kernel body) from the toolkit's cuobjdump, when the laptop has it
CUOBJ=$(command -v cuobjdump || ls /usr/lib/nvidia-cuda-toolkit/bin/cuobjdump 2>/dev/null | head -1)
if [ -n "$CUOBJ" ]; then
  "$CUOBJ" -sass bonsai_kernels.cubin > "$OUT/sass.txt" 2>&1 || echo "cuobjdump failed (see $OUT/sass.txt)"
  python3 kernel_audit.py bonsai_kernels.cubin --sass "$OUT/sass.txt" --only '^k_(ptq1[dt]_(r1|r8|add_r8)|ptq1_r4|q2c1_(set|add))$' > "$OUT/mix.txt" 2>&1
  { echo "## SASS instruction mix (static, per kernel)"; echo '```'; sed -n '/static SASS/,$p' "$OUT/mix.txt"; echo '```'; } >> "$S"
  # loop body of one 128-block: instructions between the first and last IDP in each kernel
  python3 - "$OUT/sass.txt" >> "$S" <<'PY'
import re, sys
cur, ks = None, {}
for ln in open(sys.argv[1], errors="replace"):
    m = re.search(r"Function : (\w+)", ln)
    if m: cur = m.group(1); ks[cur] = []; continue
    m = re.search(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*)", ln)
    if m and cur: ks[cur].append(m.group(1))
print("\n## SASS ops between first and last IDP (one block's decode + dot), per kernel\n```")
for k in sorted(ks):
    if not re.match(r"^k_(ptq1[dt]_(r1|r8)|ptq1_r4|q2c1_set)$", k): continue
    ops = [o for o in ks[k] if o != "NOP"]
    idx = [i for i, o in enumerate(ops) if o.startswith("IDP")]
    if not idx: continue
    body = ops[idx[0]:idx[-1] + 1]
    from collections import Counter
    c = Counter(body)
    print(f"{k:16s} {len(body):5d} ops, IDP {c['IDP']}: " + " ".join(f"{o}:{n}" for o, n in c.most_common(10)))
print("```")
PY
fi
python3 "$HERE/occ_table.py" "$M9P" bonsai_kernels.cubin > "$OUT/occ.txt" 2>&1 || fail "occ_table"
{ echo "## actual occupancy per 9B tensor role (threads as launched + dynamic staging; grid waves over 10 SMs)"; echo '```'; cat "$OUT/occ.txt"; echo '```'
  echo; echo "## static audit (cubin, 128-thread figures; for reference)"; echo '```'; cat "$OUT/audit.txt"; echo '```'; } >> "$S"

echo "== kernel (per tensor) =="
gpu_wait
NO_GEMM=1 REPS=${REPS:-40} timeout 900 ./ptq1_bench "$M9P" bonsai_kernels.cubin $TENSORS > "$OUT/ptq1_bench.txt" 2>&1 || fail "ptq1_bench exit $?"
gpu_wait
NO_GEMM=1 NO_COARSE=1 REPS=${REPS:-40} timeout 900 ./q2_bench "$M9Q2" bonsai_kernels.cubin $TENSORS > "$OUT/q2_bench.txt" 2>&1 || fail "q2_bench exit $?"
grep -q "ALL OK" "$OUT/ptq1_bench.txt" || fail "ptq1_bench checks"
grep -q "ALL OK" "$OUT/q2_bench.txt" || fail "q2_bench checks"
{ echo; echo "## per tensor role: one-column mat-vec, PTQ1_0 kernels vs Q2_0 k_q2c1"; echo '```'; python3 "$HERE/role_table.py" "$OUT/ptq1_bench.txt" "$OUT/q2_bench.txt"; echo '```'
  echo; echo "## kernel: PTQ1_0 (ptq1_bench)"; echo '```'; grep -vE '^\[|^$' "$OUT/ptq1_bench.txt"; echo '```'
  echo; echo "## kernel: Q2_0 (q2_bench)"; echo '```'; grep -vE '^\[|^$' "$OUT/q2_bench.txt"; echo '```'; } >> "$S"

echo "== e2e + split =="
gpu_wait
timeout 2400 python3 "$HERE/ptq1_cost.py" --q2 "$M9Q2" --ptq1 "$M9P" --cubin bonsai_kernels.cubin --configs "$CONFIGS" \
    --ngen "$NGEN" --rounds "$ROUNDS" --out "$OUT" --json "$OUT/cost.jsonl" > "$OUT/cost.txt" 2>&1 || fail "ptq1_cost exit $?"
grep -q "MISMATCH" "$OUT/cost.txt" && fail "a bit-identical PTQ1_0 config gave different ids from dyn"
{ echo; echo "## e2e decode + split"; echo '```'; grep -vE '^JSON|^\[' "$OUT/cost.txt" | tail -80; echo '```'; } >> "$S"
journalctl -k --since "-40min" --no-pager 2>/dev/null | grep -i xid | head -5 | sed 's/^/XID: /' | tee -a "$S"
echo; echo "FAILS=$FAILS  out: $OUT" | tee -a "$S"
exit $FAILS
