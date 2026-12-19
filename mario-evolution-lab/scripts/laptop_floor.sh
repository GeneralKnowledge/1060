#!/usr/bin/env bash
# Fixed-controller floor (~10 min): hold right / run / run + timed jump or spin
# jump / random, on the same suite (YI1-4 seen, DP2/DP4/Forest1/VD3 unseen,
# 20 paired seeds, sticky 0), compared with the learned champions evaluated
# in the sticky run. If timed jumping matches the champions on unseen levels,
# nothing they learned transfers.
#   STICKY_RUN=runs/sticky-20261219-212500 scripts/laptop_floor.sh
set -uo pipefail
lab="$(cd "$(dirname "$0")/.." && pwd)"
cd "$lab"
S="${STICKY_RUN:-runs/sticky-20261219-212500}"
venv="${MEL_VENV:-$HOME/mel-venv}"
out="runs/floor-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$out"
exec > >(tee "$out/log.txt") 2>&1
export PATH="$venv/bin:$PATH"
"$venv/bin/pip" install -q -e '.[retro,test]' || exit 1
cfg=configs/m2_structured_p100.yaml
for p in right right_run right_run_jump right_run_spin random; do
  mel evaluate --config $cfg --scripted $p --sticky 0 --out "$out/eval-$p.json" 2> "$out/eval-$p.log"
done
for n in m1 ref-best sticky-best varied-generalist; do
  [ -f "$S/eval-$n-s0.json" ] || continue
  for p in right_run_jump right_run_spin; do
    mel compare "$out/eval-$p.json" "$S/eval-$n-s0.json" > "$out/compare-$n-vs-$p.txt"
  done
done
python - "$out" "$S" <<'PY' | tee "$out/SUMMARY.txt"
import json, os, sys
out, S = sys.argv[1], sys.argv[2]
def row(label, p):
    try: r = json.load(open(p))["results"][0]
    except Exception: return
    a, b = r["summary"], r.get("summary_unseen") or {}
    print(f"  {label:22s} seen {a.get('progress_mean', 0):6.0f} (completion {a.get('completion_rate')})   unseen {b.get('progress_mean', 0):6.0f} (completion {b.get('completion_rate')})")
print("Fixed-controller floor vs learned champions (sticky 0)")
for p in ("right", "right_run", "right_run_jump", "right_run_spin", "random"):
    row("scripted " + p, f"{out}/eval-{p}.json")
for n in ("m1", "ref-best", "ref-generalist", "sticky-best", "sticky-generalist", "varied-generalist", "both-best"):
    row(n, f"{S}/eval-{n}-s0.json")
for f in sorted(os.listdir(out)):
    if f.startswith("compare-"):
        print(f); print(open(os.path.join(out, f)).read().strip())
PY
