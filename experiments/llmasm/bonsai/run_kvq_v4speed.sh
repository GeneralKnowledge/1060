#!/usr/bin/env bash
# K8/V4 attention speed-up A/B (user 2026-12-12: speed up K8/V4 attention, keep its output identical).
# Change: 4/3-bit V rows decoded once per CTA into shared memory (was once per warp, 8x), fl64 K8/V4 at 2 CTAs/SM.
# old = cubin of BASE (64fbc50), new = this commit's cubin. Checks: k8v4lm old vs new teacher-forced logits and greedy
# ids identical (must be exact); decode tok/s + cold prompt time at 32K and 64K vs fp16 and 8-bit. ~60 min.
set -u; FORCE=${FORCE:-0}
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf}
[ -f "$MODEL" ] || MODEL=$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf
[ -f "$MODEL" ] || { echo "RESULT: FAIL (no 9B model at $MODEL)"; exit 1; }
OUT=${OUT:-$HERE/kvq_runs/v4speed-$(date -u +%Y%m%dT%H%MZ)}; mkdir -p "$OUT/old" "$OUT/new"
exec > >(tee -a "$OUT/run.log") 2>&1
BASE=${BASE:-64fbc50}   # 64fbc50 = before any K8/V4 speed-up; bb3f8be = first step
echo "== run_kvq_v4speed.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD) base $BASE model $MODEL out $OUT"
. "$HERE/gpu_wait.sh"; gpu_wait
git -C "$HERE" show "$BASE:experiments/llmasm/bonsai/bonsai_kernels.cubin" > "$OUT/old.cubin" || { echo "RESULT: FAIL (old cubin)"; exit 1; }
SERVE=${SERVE:-$HERE/bonsai_serve}
[ "$SERVE" = "$HERE/bonsai_serve" ] && { gcc -O2 -Wall -Wno-unused-function -o "$HERE/bonsai_serve" "$HERE/bonsai_serve.c" -lm || { echo "RESULT: FAIL (build)"; exit 1; }; }
EV="python3 $HERE/kv8_eval.py --model $MODEL --serve $SERVE"
K84="k8v4lm:KV=8,VB=4,K=tok+rot,V=g32+lm+rot"
PLAN=${PLAN:-"prose@32768:tf+greedy+speed;prose@65536:tf+speed"}
W=${W:-256}
# alternate old / new so clock drift hits both
$EV --out "$OUT/old" --cubin "$OUT/old.cubin" run --plan "$PLAN" --window $W --configs "$K84"
$EV --out "$OUT/new" run --plan "$PLAN" --window $W --configs "$K84" "q8rot:KV=8,K=tok+rot,V=tok+rot" "fp16:"
$EV --dir "$OUT/new" report --plan "$PLAN" --window $W > /dev/null
python3 - "$OUT" <<'PY'
import json, sys, os
o = sys.argv[1]
a = json.load(open(os.path.join(o, "old", "k8v4lm.json")))["tasks"]; b = json.load(open(os.path.join(o, "new", "k8v4lm.json")))["tasks"]
ok = True
print("\n| doc | identical tf | identical greedy | old tok/s | new tok/s | old prompt s | new prompt s |\n|---|---|---|---|---|---|---|")
for k in a:
    x, y = a[k], b.get(k, {})
    tf = x.get("tf", {}).get("steps") == y.get("tf", {}).get("steps") if "tf" in x else None
    gr = x.get("greedy") == y.get("greedy") if "greedy" in x else None
    ok &= tf is not False and gr is not False
    f = lambda t: (t.get("tf", {}).get("prompt_ms") or 0) / 1e3
    print(f"| {k} | {tf} | {gr} | {x.get('speed', {}).get('tok_s')} | {y.get('speed', {}).get('tok_s')} | {f(x):.1f} | {f(y):.1f} |")
print("RESULT:", "PASS (k8v4lm old == new)" if ok else "FAIL (k8v4lm output changed)")
PY
for c in fp16 q8rot k8v4lm; do python3 -c "
import json,sys; t=json.load(open('$OUT/new/$c.json'))['tasks']
print('$c', ' '.join(f\"{k}: {v.get('speed',{}).get('tok_s')} tok/s, prompt {v.get('tf',{}).get('prompt_ms',0)/1e3:.1f} s\" for k,v in t.items()))"; done
