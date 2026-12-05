#!/bin/bash
# A/B of the audit's kernel fixes on the PR 21 engine (~6 min, GPU must be free; waits for it).
# Each configuration: 64 greedy tokens x 3 in-process repeats; decode tok/s (best of runs 2-3) and
# whether the 64 token ids match the unmodified engine. Then a per-kernel profile of the best
# configuration and the per-layer fp32 check (run_bonsai.sh CHECK=1) with it.
#   MODEL=... (default 9B)   SKIP_CHECK=1 skips the per-layer check
set -u -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/../.." && pwd)"
ENG="$REPO/experiments/llmasm/bonsai"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
OUT="$REPO/hetero/results/stage1/$(date -u +%Y%m%dT%H%M%SZ)-opts"; mkdir -p "$OUT"
FORCE=${FORCE:-}; . "$ENG/gpu_wait.sh"; gpu_wait
gcc -O2 -Wall -Wno-unused-function -o "$ENG/bonsai_pascal" "$ENG/bonsai_pascal.c" -lm || exit 1
TOKS="760,6511,314,9338,369"
START=$(date +%s)
xid() { journalctl -k --since "@$START" --no-pager 2>/dev/null | grep -i xid | head -5; }
run() {  # $1 label, rest: env assignments
  local label=$1; shift
  env "$@" BONSAI_REPEAT=3 timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$TOKS" 64 1024 > "$OUT/$label.log" 2>&1
  local rc=$?
  local tps=$(grep -oP 'run [23]: decode .*?\(\K[0-9.]+(?= tok/s)' "$OUT/$label.log" | sort -n | tail -1)
  local ids=$(grep 'generated:' "$OUT/$label.log" | sed 's/.*generated: //')
  echo "$label|$*|$rc|${tps:-?}|$ids" >> "$OUT/opts.psv"
}
: > "$OUT/opts.psv"
run base BONSAI_PB_VARIANT=
run prep2_g4 BONSAI_PREP2=4 BONSAI_PB_VARIANT=
run prep2_g8 BONSAI_PREP2=8 BONSAI_PB_VARIANT=
run prep2_g16 BONSAI_PREP2=16 BONSAI_PB_VARIANT=
run add_r2 BONSAI_ADD_R=2 BONSAI_PB_VARIANT=
run add_r1 BONSAI_ADD_R=1 BONSAI_PB_VARIANT=
run noconstinv BONSAI_PB_VARIANT=noconstinv
[ -n "$(xid)" ] && { echo "Xid seen:"; xid; }
python3 - "$OUT/opts.psv" <<'PY' | tee "$OUT/opts.md"
import sys
rows=[l.rstrip("\n").split("|") for l in open(sys.argv[1]) if l.strip()]
b=rows[0]; base=float(b[3]) if b[3]!="?" else None
print("| config | env | exit | decode tok/s | vs base | same 64 ids |\n|---|---|---:|---:|---:|---|")
for lab,env,rc,tps,ids in rows:
    d=f"{float(tps)/base-1:+.1%}" if base and tps!="?" else "?"
    print(f"| {lab} | {env} | {rc} | {tps} | {d} | {'yes' if ids==b[4] and ids else 'NO'} |")
PY
# best combination: the fastest prep2 G and add R that kept the ids, plus noconstinv if it did
BEST=$(python3 - "$OUT/opts.psv" <<'PY'
import sys
rows=[l.rstrip("\n").split("|") for l in open(sys.argv[1]) if l.strip()]
b=rows[0]; ok=lambda r: r[2]=="0" and r[4]==b[4] and r[3]!="?"
env=[]
for pre in ("prep2_","add_"):
    c=[r for r in rows if r[0].startswith(pre) and ok(r) and float(r[3])>float(b[3])]
    if c: env.append(max(c,key=lambda r: float(r[3]))[1].split()[0])
n=[r for r in rows if r[0]=="noconstinv" and ok(r)]
env.append("BONSAI_PB_VARIANT=noconstinv" if n else "BONSAI_PB_VARIANT=")
print(" ".join(env))
PY
)
echo "best combination: $BEST"
run combined $BEST
tail -1 "$OUT/opts.psv" | awk -F'|' -v b="$(head -1 "$OUT/opts.psv" | cut -d'|' -f4,5)" '{split(b,x,"|"); printf "combined: %s tok/s vs base %s, same ids: %s\n", $4, x[1], ($5==x[2] ? "yes" : "NO")}' | tee -a "$OUT/opts.md"
env $BEST MODELS="$MODEL" FORCE=1 "$HERE/run_profile.sh" | tail -25 | tee "$OUT/profile_best.txt"
if [ -z "${SKIP_CHECK:-}" ]; then
  echo "== per-layer fp32 check with: $BEST"
  env $BEST CHECK=1 MODEL="$MODEL" FORCE=1 "$ENG/run_bonsai.sh" 2>&1 | tail -12 | tee "$OUT/check.txt"
fi
echo "== batched prefill on llm.asm's T-column path: 256-token prompt, T = 1, 2, 4 tokens per pass"
LONG=$(python3 -c "t='$TOKS'.split(','); print(','.join((t*60)[:256]))")
for T in 1 2 4; do
  BONSAI_T=$T timeout 300 "$ENG/bonsai_pascal" "$MODEL" "$ENG/bonsai_kernels.cubin" "$LONG" 8 1024 > "$OUT/prefill_T$T.log" 2>&1
  grep -E "^\[bonsai\] T=$T:" "$OUT/prefill_T$T.log" | tee -a "$OUT/prefill.txt"
  grep 'argmax per position' "$OUT/prefill_T$T.log" | sed 's/.*position: //' > "$OUT/prefill_T$T.ids"
done
for T in 2 4; do cmp -s "$OUT/prefill_T1.ids" "$OUT/prefill_T$T.ids" && echo "T=$T: argmax at all 256 positions identical to T=1" || echo "T=$T: argmax DIFFERS from T=1"; done | tee -a "$OUT/prefill.txt"
xid
echo "results in $OUT"
