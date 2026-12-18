#!/usr/bin/env bash
# Milestone 1 check on the laptop (about 25-35 minutes, CPU only, GPU idle).
#   1. install into a venv, run the test suite
#   2. doctor: emulator, ROM hash, RAM-map probe on the original save states
#   3. legacy reproduction: do the original checkpoints still play their
#      levels the same way on stable-retro (all 20 genomes, legacy rules)?
#   4. a short, equal-budget training of legacy NEAT and the modern baseline
#   5. both champions on the same evaluation suite
# Results go to runs/m1-<time>/ and a SUMMARY.txt is printed at the end.
# Needs: the Super Mario World (USA) ROM imported once with
#   ~/mel-venv/bin/python -m stable_retro.import /path/to/dir/with/the/rom
set -euo pipefail
lab="$(cd "$(dirname "$0")/.." && pwd)"
cd "$lab"
GENS="${GENS:-5}"
WORKERS="${WORKERS:-3}"
venv="${MEL_VENV:-$HOME/mel-venv}"
out="runs/m1-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$out"
exec > >(tee "$out/log.txt") 2>&1

[ -x "$venv/bin/python" ] || python3 -m venv "$venv"
"$venv/bin/pip" install -q -e '.[retro,test]'
export PATH="$venv/bin:$PATH"
./legacy/fetch_legacy.sh

echo "== tests"; python -m pytest -q -W ignore::DeprecationWarning | tail -3

echo "== doctor"
mel --json doctor --states YoshiIsland2Yellow,YoshiIsland1,YoshiIsland2 > "$out/doctor.json" || true
python - "$out/doctor.json" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print("versions", d["versions"]); print("rom", d["rom"])
for s, p in d.get("probes", {}).items():
    print(s, p.get("error") or {k: p["reset_info"].get(k) for k in ("x", "lives", "score", "game_mode", "translevel")}, "x after", p.get("x_after"))
if not d["rom"].get("found"):
    print("\nNo ROM: import it with  python -m stable_retro.import <dir>  and rerun."); sys.exit(3)
PY

echo "== legacy reproduction (original checkpoints, original rules)"
for pair in "YoshiIsland2:YoshiIsland2Yellow" "YoshiIsland1:YoshiIsland1" "260:YoshiIsland2Yellow"; do
  ck="${pair%%:*}"; st="${pair##*:}"
  mel evaluate --config configs/legacy_neat.yaml --checkpoint "legacy/original_neat/checkpoints/neat-checkpoint-$ck" \
     --all --fitness legacy --states "$st" --seeds 0 --noop-max 0 --out "$out/legacy-$ck-on-$st.json" 2> "$out/legacy-$ck-on-$st.log" || true
  tail -n 20 "$out/legacy-$ck-on-$st.log" | sed "s/^/  [$ck on $st] /"
done

echo "== training, $GENS generations each"
mel --json train --config configs/legacy_neat.yaml --generations "$GENS" --runs-dir "$out/train" > "$out/train-legacy.json"
mel --json train --config configs/baseline_neat.yaml --generations "$GENS" --workers "$WORKERS" --runs-dir "$out/train" > "$out/train-modern.json"

echo "== common evaluation suite (5 seeds, up to 30 no-op frames)"
for kind in legacy modern; do
  cfg=configs/legacy_neat.yaml; [ $kind = modern ] && cfg=configs/baseline_neat.yaml
  rd=$(python -c "import json;print(json.load(open('$out/train-$kind.json'))['run_dir'])")
  mel evaluate --config $cfg --agent "$rd/champions/best.pkl.gz" --out "$out/eval-$kind.json" 2>&1 | tail -1
done

python - "$out" <<'PY' | tee "$out/SUMMARY.txt"
import json, sys, glob, os
out = sys.argv[1]
print("M1 summary", out)
for f in sorted(glob.glob(f"{out}/legacy-*.json")):
    res = json.load(open(f))["results"]
    comp = [r["agent"]["genome_key"] for r in res if r["summary"].get("completion_rate")]
    fits = sorted((r["episodes"][0]["fitness"] for r in res if not r["episodes"][0].get("error")), reverse=True)[:3]
    errs = sum(r["summary"]["errors"] for r in res)
    print(f"{os.path.basename(f)}: {len(res)} genomes, completed by {comp or 'none'}, top legacy fitness {fits}, errors {errs}")
for kind in ("legacy", "modern"):
    t = json.load(open(f"{out}/train-{kind}.json"))
    m = [json.loads(l) for l in open(os.path.join(t["run_dir"], "metrics.jsonl"))]
    fps = [x["frames_per_second"] for x in m if x["frames_per_second"]]
    print(f"train {kind}: {t['generations_run']} gens in {t['seconds']} s, best {t['best_fitness']}, "
          f"max progress per gen {[x['max_progress'] for x in m]}, fps {min(fps)}-{max(fps)}, failures {sum(x['failures'] for x in m)}")
    e = json.load(open(f"{out}/eval-{kind}.json"))["results"][0]["summary"]
    print(f"eval {kind}: completion {e.get('completion_rate')}, progress {e.get('progress_mean')} ± {e.get('progress_std')}, deaths {e.get('death_rate')}, distinct traces {e.get('distinct_action_traces')}")
PY
