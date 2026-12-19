#!/usr/bin/env bash
# Baseline run (about 1 hour, CPU only): legacy, modern and structured NEAT,
# 50 generations each (25-minute cap per mode), 2 workers, CPU guard pausing
# at 85 °C until 75 °C. Then every champion on the seen + 3 unseen levels,
# paired comparisons, reports, and a video of the best original checkpoint
# genome on Yoshi's Island 2 (why doesn't it finish?).
set -uo pipefail
lab="$(cd "$(dirname "$0")/.." && pwd)"
cd "$lab"
GENS="${GENS:-50}"; WORKERS="${WORKERS:-2}"; CAP="${CAP:-25}"
venv="${MEL_VENV:-$HOME/mel-venv}"
out="runs/baseline-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$out"
exec > >(tee "$out/log.txt") 2>&1
"$venv/bin/pip" install -q -e '.[retro,test]' || exit 1
export PATH="$venv/bin:$PATH"
./legacy/fetch_legacy.sh > /dev/null || exit 1
guard=(--pause-c 85 --resume-c 75 --max-minutes "$CAP")

echo "== best original checkpoint genome on YoshiIsland2Yellow (legacy rules), video"
mel evaluate --config configs/legacy_neat.yaml --checkpoint legacy/original_neat/checkpoints/neat-checkpoint-YoshiIsland2 \
   --all --fitness legacy --states YoshiIsland2Yellow --heldout "" --seeds 0 --noop-max 0 --out "$out/ck-yi2.json" 2>/dev/null
key=$(python -c "import json;r=json.load(open('$out/ck-yi2.json'))['results'];b=max(r,key=lambda x:x['episodes'][0]['fitness']);print(b['agent']['genome_key'])")
mel --json replay --config configs/legacy_neat.yaml --checkpoint legacy/original_neat/checkpoints/neat-checkpoint-YoshiIsland2 \
   --genome-key "$key" --state YoshiIsland2Yellow --noop-max 0 --fitness legacy --video "$out/original-champion-yi2.mp4" > "$out/ck-yi2-replay.json"

for kind in legacy modern structured; do
  cfg=configs/legacy_neat.yaml; w=1
  [ $kind = modern ] && { cfg=configs/baseline_neat.yaml; w=$WORKERS; }
  [ $kind = structured ] && { cfg=configs/structured_neat.yaml; w=$WORKERS; }
  echo "== train $kind ($GENS generations, $w workers)"
  mel --json train --config $cfg --generations "$GENS" --workers $w "${guard[@]}" --runs-dir "$out/train" > "$out/train-$kind.json"
  rd=$(python -c "import json;print(json.load(open('$out/train-$kind.json'))['run_dir'])")
  mel evaluate --config $cfg --agent "$rd/champions/best.pkl.gz" --out "$out/eval-$kind.json" 2> "$out/eval-$kind.log"
  mel report "$rd" > /dev/null
  mel replay --config $cfg --agent "$rd/champions/best.pkl.gz" --video "$out/champion-$kind.mp4" > /dev/null
done
mel compare "$out/eval-legacy.json" "$out/eval-modern.json" > "$out/compare-modern-vs-legacy.txt"
mel compare "$out/eval-modern.json" "$out/eval-structured.json" > "$out/compare-structured-vs-modern.txt"
mel compare "$out/eval-legacy.json" "$out/eval-structured.json" > "$out/compare-structured-vs-legacy.txt"

python - "$out" <<'PY' | tee "$out/SUMMARY.txt"
import json, os, sys
out = sys.argv[1]
def load(p):
    try: return json.load(open(p))
    except Exception as e: return {"_error": repr(e)}
print("Baseline summary", out)
r = load(f"{out}/ck-yi2-replay.json")
print("original YI2 checkpoint best genome:", {k: r.get(k) for k in ("fitness", "stop_reason", "frames")}, r.get("components"))
for kind in ("legacy", "modern", "structured"):
    t = load(f"{out}/train-{kind}.json")
    if "_error" in t: print(kind, "FAILED", t["_error"]); continue
    m = [json.loads(l) for l in open(os.path.join(t["run_dir"], "metrics.jsonl"))]
    prog = [x["max_progress"] for x in m]
    print(f"train {kind}: {t['status']}, {t['generations_run']} gens, {t['seconds']} s, best {t['best_fitness']}, "
          f"max progress every 5th gen {prog[::5]} last {prog[-1]}, gens with a completion {sum(x['completion_rate'] > 0 for x in m)}, "
          f"budget {t['budget']}")
    e = load(f"{out}/eval-{kind}.json")
    if "_error" in e: print("eval FAILED"); continue
    res = e["results"][0]
    for label, s in (("seen", res["summary"]), ("unseen", res.get("summary_unseen"))):
        if s: print(f"  eval [{label}]: completion {s.get('completion_rate')}, progress {s.get('progress_mean'):.0f} ± {s.get('progress_std'):.0f}, deaths {s.get('death_rate')}")
    rep = os.path.join(t["run_dir"], "REPORT.md")
    if os.path.exists(rep):
        print("  " + open(rep).read().split("## What this run showed", 1)[-1].strip()[:1200].replace("\n", "\n  "))
for f in sorted(os.listdir(out)):
    if f.startswith("compare-"):
        print(f); print(open(os.path.join(out, f)).read().strip())
print("videos:", sorted(f for f in os.listdir(out) if f.endswith(".mp4")))
PY
