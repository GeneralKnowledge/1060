#!/usr/bin/env bash
# Milestone 1 check on the laptop (about 40 minutes, CPU only, GPU idle).
#   1. install into a venv, run the test suite
#   2. doctor: emulator, ROM hash, RAM map + structured grid probe
#   3. legacy reproduction: do the original checkpoints still play their
#      levels on stable-retro (all 20 genomes, original rules)?
#   4. the untouched original marioworld.py, 2 generations, compared genome by
#      genome with the lab's legacy mode (same seed)
#   5. equal-budget training: legacy, modern baseline, structured observations
#   6. every champion on the same suite, seen level + 3 unseen levels;
#      paired comparisons; run reports; exact replay of a recorded episode
# Everything lands in runs/m1-<time>/; SUMMARY.txt is printed at the end.
# The ROM must be imported first (scripts/import_rom.sh <zip or rom>).
set -uo pipefail
lab="$(cd "$(dirname "$0")/.." && pwd)"
cd "$lab"
GENS="${GENS:-5}"
WORKERS="${WORKERS:-3}"
venv="${MEL_VENV:-$HOME/mel-venv}"
out="runs/m1-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$out"
exec > >(tee "$out/log.txt") 2>&1

[ -x "$venv/bin/python" ] || python3 -m venv "$venv"
"$venv/bin/pip" install -q -e '.[retro,test]' || exit 1
export PATH="$venv/bin:$PATH"
./legacy/fetch_legacy.sh || exit 1

echo "== tests"
python -m pytest -q -W ignore::DeprecationWarning -k "not identical_fitness" | tail -3

echo "== doctor"
mel --json doctor --states YoshiIsland2Yellow,YoshiIsland1,YoshiIsland4Yellow > "$out/doctor.json"
python - "$out/doctor.json" <<'PY' || exit 3
import json, sys
d = json.load(open(sys.argv[1]))
print("versions", d["versions"]); print("rom", d["rom"])
for s, p in d.get("probes", {}).items():
    if p.get("error"):
        print(s, "ERROR", p["error"]); continue
    print(s, {k: p["reset_info"].get(k) for k in ("x", "y", "lives", "score", "game_mode", "translevel")},
          "after", p["frames"], "frames: x", p["x_after"], "speed", p["speed_after"], "airborne", p["airborne_after"],
          "sprites", p["sprites_after"])
    print("\n".join("   " + row for row in p["grid_after"]))
if not d["rom"].get("found"):
    print("\nNo ROM: run scripts/import_rom.sh <zip or rom> and rerun."); sys.exit(3)
PY

echo "== legacy reproduction (original checkpoints, original rules)"
for pair in "YoshiIsland2:YoshiIsland2Yellow" "YoshiIsland1:YoshiIsland1" "260:YoshiIsland2Yellow"; do
  ck="${pair%%:*}"; st="${pair##*:}"
  mel evaluate --config configs/legacy_neat.yaml --checkpoint "legacy/original_neat/checkpoints/neat-checkpoint-$ck" \
     --all --fitness legacy --states "$st" --heldout "" --seeds 0 --noop-max 0 \
     --out "$out/legacy-$ck-on-$st.json" 2> "$out/legacy-$ck-on-$st.log"
done

echo "== training, $GENS generations each"
mel --json train --config configs/legacy_neat.yaml --generations "$GENS" --runs-dir "$out/train" > "$out/train-legacy.json"
mel --json train --config configs/baseline_neat.yaml --generations "$GENS" --workers "$WORKERS" --runs-dir "$out/train" > "$out/train-modern.json"
mel --json train --config configs/structured_neat.yaml --generations "$GENS" --workers "$WORKERS" --runs-dir "$out/train" > "$out/train-structured.json"

echo "== the untouched original marioworld.py, 2 generations, seed 1"
python legacy/run_original.py --out "$out/original" --generations 2 --seed 1 > "$out/original.log" 2>&1

echo "== evaluation suite: seen level + 3 unseen, 5 seeds, up to 30 no-op frames"
for kind in legacy modern structured; do
  cfg=configs/legacy_neat.yaml
  [ $kind = modern ] && cfg=configs/baseline_neat.yaml
  [ $kind = structured ] && cfg=configs/structured_neat.yaml
  rd=$(python -c "import json;print(json.load(open('$out/train-$kind.json'))['run_dir'])")
  mel evaluate --config $cfg --agent "$rd/champions/best.pkl.gz" --out "$out/eval-$kind.json" 2> "$out/eval-$kind.log"
  mel report "$rd" > /dev/null
done
mel compare "$out/eval-legacy.json" "$out/eval-modern.json" > "$out/compare-modern-vs-legacy.txt"
mel compare "$out/eval-modern.json" "$out/eval-structured.json" > "$out/compare-structured-vs-modern.txt"

echo "== exact replay of a recorded episode on the emulator"
rd=$(python -c "import json;print(json.load(open('$out/train-modern.json'))['run_dir'])")
key=$(python -c "import json;print(json.loads(open('$rd/metrics.jsonl').readline())['best_key'])")
mel --json replay-trace --run "$rd" --generation 0 --key "$key" --video "$out/replay-modern-gen0.mp4" > "$out/replay.json"

python - "$out" <<'PY' | tee "$out/SUMMARY.txt"
import glob, gzip, json, os, sys
out = sys.argv[1]
def load(p):
    try:
        return json.load(open(p))
    except Exception as e:  # noqa: BLE001
        return {"_error": repr(e)}
print("M1 summary", out)
for f in sorted(glob.glob(f"{out}/legacy-*.json")):
    d = load(f)
    if "_error" in d:
        print(os.path.basename(f), "FAILED", d["_error"]); continue
    res = d["results"]
    comp = [r["agent"]["genome_key"] for r in res if r["summary"].get("completion_rate")]
    fits = sorted((r["episodes"][0]["fitness"] for r in res if not r["episodes"][0].get("error")), reverse=True)[:3]
    prog = max((r["episodes"][0]["components"].get("progress", 0) for r in res if not r["episodes"][0].get("error")), default=None)
    print(f"{os.path.basename(f)}: {len(res)} genomes, completed by {comp or 'none'}, top legacy fitness {fits}, "
          f"max progress {prog}, errors {sum(r['summary']['errors'] for r in res)}")
runs = {}
for kind in ("legacy", "modern", "structured"):
    t = load(f"{out}/train-{kind}.json")
    if "_error" in t:
        print(f"train {kind}: FAILED {t['_error']}"); continue
    runs[kind] = t["run_dir"]
    m = [json.loads(l) for l in open(os.path.join(t["run_dir"], "metrics.jsonl"))]
    fps = [x["frames_per_second"] for x in m if x["frames_per_second"]]
    print(f"train {kind}: {t['status']}, {t['generations_run']} gens in {t['seconds']} s, best {t['best_fitness']}, "
          f"max progress/gen {[x['max_progress'] for x in m]}, completion/gen {[round(x['completion_rate'], 2) for x in m]}, "
          f"fps {min(fps) if fps else '-'}-{max(fps) if fps else '-'}, cpu max {t['budget'].get('max_cpu_temp_c')}C, failures {sum(x['failures'] for x in m)}")
    e = load(f"{out}/eval-{kind}.json")
    if "_error" in e:
        print(f"eval {kind}: FAILED"); continue
    r = e["results"][0]
    for label, s in (("seen", r["summary"]), ("unseen", r.get("summary_unseen"))):
        if s:
            print(f"eval {kind} [{label}]: completion {s.get('completion_rate')}, progress {s.get('progress_mean')} ± "
                  f"{s.get('progress_std')}, deaths {s.get('death_rate')}, errors {s['errors']}")
for f in sorted(glob.glob(f"{out}/compare-*.txt")):
    print(os.path.basename(f)); print(open(f).read().strip())
orig = f"{out}/original/fitness.jsonl"
if os.path.exists(orig) and "legacy" in runs:
    o = [json.loads(l) for l in open(orig)]
    same = []
    for rec in o:
        g = rec["generation"]
        p = os.path.join(runs["legacy"], "episodes", f"gen-{g:05d}.jsonl.gz")
        lab = {str(x["key"]): x["fitness"] for x in map(json.loads, gzip.open(p, "rt"))} if os.path.exists(p) else None
        same.append(lab == rec["fitness"])
    print(f"original marioworld.py vs lab legacy mode, per-genome fitness identical per generation: {same}")
else:
    print("original marioworld.py run: FAILED, see original.log")
rp = load(f"{out}/replay.json")
print("replay from recorded trace:", "identical" if rp.get("identical") else rp)
for kind, rd in runs.items():
    rep = os.path.join(rd, "REPORT.md")
    if os.path.exists(rep):
        txt = open(rep).read()
        print(f"\n--- {kind} report: what this run showed")
        print(txt.split("## What this run showed", 1)[-1].strip()[:1500])
PY
