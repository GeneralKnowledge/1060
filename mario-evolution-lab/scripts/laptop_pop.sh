#!/usr/bin/env bash
# Equal-budget population test, structured track: population 100 x 10
# generations vs the M2 run's 20 x 50 (same levels, seeds and evaluation).
# Compares both champions with the M2 (pop 20) champions and the M1 champion
# on 20 paired seeds.
#   M2=runs/m2-20261219-172929 BASELINE=runs/baseline-20261219-030616 scripts/laptop_pop.sh
set -uo pipefail
lab="$(cd "$(dirname "$0")/.." && pwd)"
cd "$lab"
M2="${M2:-runs/m2-20261219-172929}"; BASELINE="${BASELINE:-runs/baseline-20261219-030616}"
WORKERS="${WORKERS:-2}"; CAP="${CAP:-60}"
venv="${MEL_VENV:-$HOME/mel-venv}"
out="runs/pop100-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$out"
exec > >(tee "$out/log.txt") 2>&1
nt=/sys/devices/system/cpu/intel_pstate/no_turbo
turbo="unknown"; [ -r $nt ] && { [ "$(cat $nt)" = 1 ] && turbo=off || turbo=ON; }
echo "CPU turbo: $turbo"
if [ "$turbo" = ON ] && [ -z "${ALLOW_TURBO:-}" ]; then
  echo "Turbo is on: turn it off first (echo 1 | sudo tee $nt) or set ALLOW_TURBO=1"; exit 3
fi
"$venv/bin/pip" install -q -e '.[retro,test]' || exit 1
export PATH="$venv/bin:$PATH"
./legacy/fetch_legacy.sh > /dev/null || exit 1
cfg=configs/m2_structured_p100.yaml
echo "== train population 100 x 10 generations"
mel --json train --config $cfg --workers "$WORKERS" --pause-c 85 --resume-c 75 --max-minutes "$CAP" \
    --runs-dir "$out/train" > "$out/train.json" || { echo "train FAILED"; exit 1; }
rd=$(python -c "import json;print(json.load(open('$out/train.json'))['run_dir'])")
mel report "$rd" > /dev/null
for champ in best generalist; do
  [ -f "$rd/champions/$champ.pkl.gz" ] && mel evaluate --config $cfg --agent "$rd/champions/$champ.pkl.gz" \
      --out "$out/eval-p100-$champ.json" 2> "$out/eval-p100-$champ.log"
done
for champ in best generalist; do
  [ -f "$out/eval-p100-$champ.json" ] || continue
  for ref in best generalist m1; do
    [ -f "$M2/eval-structured-$ref.json" ] && mel compare "$M2/eval-structured-$ref.json" "$out/eval-p100-$champ.json" \
        > "$out/compare-p100-$champ-vs-p20-$ref.txt"
  done
done
python - "$out" "$M2" <<'PY' | tee "$out/SUMMARY.txt"
import json, os, sys
out, m2 = sys.argv[1], sys.argv[2]
def load(p):
    try: return json.load(open(p))
    except Exception as e: return {"_error": repr(e)}
t = load(f"{out}/train.json")
print("Population 100 x 10 vs 20 x 50 (structured)", out)
if "_error" in t: print("train FAILED", t["_error"]); sys.exit()
rd = t["run_dir"]
m = [json.loads(l) for l in open(os.path.join(rd, "metrics.jsonl"))]
th = [json.loads(l)["cpu_c"] for l in open(os.path.join(rd, "thermal.jsonl"))]
th = [x for x in th if x is not None]
print(f"train: {t['status']}, {t['generations_run']} gens, {t['seconds']} s, best {t['best_fitness']}, "
      f"max progress per gen {[x['max_progress'] for x in m]}, completions in {sum(x['completion_rate'] > 0 for x in m)} gens, "
      f"species {[x['species'] for x in m]}, evaluations {sum(x['population'] for x in m)}")
print(f"safety: cpu max {max(th) if th else None}C, pauses {t['budget'].get('thermal_pause_minutes')} min, "
      f"aborted {t.get('aborted_genomes')}, failures {sum(x['failures'] for x in m)}")
p20 = [json.loads(l) for l in open(os.path.join(load(f"{m2}/train-structured.json").get("run_dir", ""), "metrics.jsonl"))] \
      if os.path.exists(f"{m2}/train-structured.json") else []
if p20: print(f"pop 20 reference: evaluations {sum(x['population'] for x in p20)}, completions in {sum(x['completion_rate'] > 0 for x in p20)} gens")
print("generalist:", t.get("generalist"))
rows = [("p100", c, f"{out}/eval-p100-{c}.json") for c in ("best", "generalist")] + \
       [("p20", c, f"{m2}/eval-structured-{c}.json") for c in ("best", "generalist", "m1")]
for pop, c, p in rows:
    e = load(p)
    if "_error" in e: continue
    r = e["results"][0]
    for label, s in (("train levels", r["summary"]), ("test levels", r.get("summary_unseen"))):
        if s: print(f"  {pop} {c:10s} [{label}]: completion {s.get('completion_rate')}, progress {s.get('progress_mean'):.0f} ± {s.get('progress_std'):.0f}, deaths {s.get('death_rate')}")
for f in sorted(os.listdir(out)):
    if f.startswith("compare-"):
        print(f); print(open(os.path.join(out, f)).read().strip())
PY
