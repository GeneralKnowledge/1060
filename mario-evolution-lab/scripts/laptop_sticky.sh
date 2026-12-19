#!/usr/bin/env bash
# Sticky actions + varied levels (structured, population 100 x 10, equal budget).
# Arms: sticky (YI1-4, sticky 0.25), varied (11 levels), both. The reference
# arm is the existing population-100 run (same config otherwise, same seed).
# Every champion (arms, reference, M1) is evaluated with sticky actions off
# and at 0.25 on the same 20 paired seeds, on YI1-4 ("seen") and the 4 test
# levels ("unseen"). Validation inside training uses the arm's own setting.
#   REF=runs/pop100-20261219-194943 BASELINE=runs/baseline-20261219-030616 scripts/laptop_sticky.sh
#   ARMS="sticky" ...   (one arm only, ~35 min)
set -uo pipefail
lab="$(cd "$(dirname "$0")/.." && pwd)"
cd "$lab"
REF="${REF:-runs/pop100-20261219-194943}"; BASELINE="${BASELINE:-runs/baseline-20261219-030616}"
ARMS="${ARMS:-sticky varied both}"; WORKERS="${WORKERS:-2}"; CAP="${CAP:-60}"; P="${STICKY:-0.25}"
venv="${MEL_VENV:-$HOME/mel-venv}"
out="runs/sticky-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$out"
exec > >(tee "$out/log.txt") 2>&1
nt=/sys/devices/system/cpu/intel_pstate/no_turbo
turbo="unknown"; [ -r $nt ] && { [ "$(cat $nt)" = 1 ] && turbo=off || turbo=ON; }
echo "CPU turbo: $turbo  arms=[$ARMS] ref=$REF"
if [ "$turbo" = ON ] && [ -z "${ALLOW_TURBO:-}" ]; then
  echo "Turbo is on: turn it off first (echo 1 | sudo tee $nt) or set ALLOW_TURBO=1"; exit 3
fi
"$venv/bin/pip" install -q -e '.[retro,test]' || exit 1
export PATH="$venv/bin:$PATH"
./legacy/fetch_legacy.sh > /dev/null || exit 1
refcfg=configs/m2_structured_p100.yaml

ev() {  # ev <config> <agent> <name>: evaluate at sticky 0 and $P
  mel evaluate --config "$1" --agent "$2" --sticky 0 --out "$out/eval-$3-s0.json" 2> "$out/eval-$3-s0.log"
  mel evaluate --config "$1" --agent "$2" --sticky "$P" --out "$out/eval-$3-s$P.json" 2> "$out/eval-$3-s$P.log"
}

# Reference champions (population 100, no sticky, YI1-4) and the M1 structured champion.
rrd=$(python -c "import json;print(json.load(open('$REF/train.json'))['run_dir'])")
for c in best generalist; do ev $refcfg "$rrd/champions/$c.pkl.gz" "ref-$c"; done
m1=$(python -c "import json;print(json.load(open('$BASELINE/train-structured.json'))['run_dir'])")/champions/best.pkl.gz
ev $refcfg "$m1" "m1"

for arm in $ARMS; do
  cfg=configs/m2s_$arm.yaml
  echo "== train arm $arm"
  mel --json train --config $cfg --workers "$WORKERS" --pause-c 85 --resume-c 75 --max-minutes "$CAP" \
      --runs-dir "$out/train" > "$out/train-$arm.json" || { echo "train $arm FAILED"; continue; }
  rd=$(python -c "import json;print(json.load(open('$out/train-$arm.json'))['run_dir'])")
  mel report "$rd" > /dev/null
  for c in best generalist; do
    [ -f "$rd/champions/$c.pkl.gz" ] || continue
    ev $cfg "$rd/champions/$c.pkl.gz" "$arm-$c"
    for s in 0 "$P"; do
      mel compare "$out/eval-ref-$c-s$s.json" "$out/eval-$arm-$c-s$s.json" > "$out/compare-$arm-$c-vs-ref-s$s.txt"
    done
  done
done

python - "$out" "$P" <<'PY' | tee "$out/SUMMARY.txt"
import json, os, sys
out, P = sys.argv[1], sys.argv[2]
def load(p):
    try: return json.load(open(p))
    except Exception as e: return {"_error": repr(e)}
print("Sticky actions + varied levels (structured, pop 100 x 10)", out)
for arm in ("sticky", "varied", "both"):
    t = load(f"{out}/train-{arm}.json")
    if "_error" in t: continue
    rd = t["run_dir"]
    m = [json.loads(l) for l in open(os.path.join(rd, "metrics.jsonl"))]
    th = [x for x in (json.loads(l)["cpu_c"] for l in open(os.path.join(rd, "thermal.jsonl"))) if x is not None]
    print(f"train {arm}: {t['status']}, {t['generations_run']} gens, {t['seconds']} s, best {t['best_fitness']}, "
          f"max progress {[x['max_progress'] for x in m]}, completion gens {sum(x['completion_rate'] > 0 for x in m)}, "
          f"cpu max {max(th) if th else None}C, pauses {t['budget'].get('thermal_pause_minutes')} min, aborted {t.get('aborted_genomes')}, "
          f"generalist gen {(t.get('generalist') or {}).get('generation')}")
print(f"\nprogress mean (completion) | seen = YI1-4, unseen = DP2/DP4/Forest1/VD3 | sticky 0 -> {P}")
names = ["m1", "ref-best", "ref-generalist"] + [f"{a}-{c}" for a in ("sticky", "varied", "both") for c in ("best", "generalist")]
for n in names:
    cells = []
    for s in ("0", P):
        e = load(f"{out}/eval-{n}-s{s}.json")
        if "_error" in e: cells.append("-"); continue
        r = e["results"][0]
        a, b = r["summary"], r.get("summary_unseen") or {}
        cells.append(f"seen {a.get('progress_mean', 0):.0f} ({a.get('completion_rate')}) unseen {b.get('progress_mean', 0):.0f}")
    if any(c != "-" for c in cells):
        print(f"  {n:18s} s0: {cells[0]:40s} s{P}: {cells[1]}")
for f in sorted(os.listdir(out)):
    if f.startswith("compare-"):
        print(f); print(open(os.path.join(out, f)).read().strip())
PY
