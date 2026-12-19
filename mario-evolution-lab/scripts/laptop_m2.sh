#!/usr/bin/env bash
# M2 on the laptop: obstacle study on the M1 baseline run, then multi-level
# NEAT for the three tracks (legacy / modern / structured), each with its
# training champion and generalist champion evaluated on the training levels
# (Yoshi's Island 1-4) and the test levels (DP2, DP4, Forest1, VD3) with
# 20 paired seeds, and compared with the M1 champion of the same track.
#
# Safety: 2 workers, guard before every genome (pause 85 °C, resume 75),
# hard abort at 95 °C inside an episode, 120 s per episode, 5 min per
# generation, CAP minutes per track, CPU temperature logged every second.
#
#   GENS=50 CAP=40 BASELINE=runs/baseline-20261219-030616 scripts/laptop_m2.sh
#   TRACKS="modern" GENS=20 CAP=20 ...   (a shorter first look)
set -uo pipefail
lab="$(cd "$(dirname "$0")/.." && pwd)"
cd "$lab"
GENS="${GENS:-50}"; WORKERS="${WORKERS:-2}"; CAP="${CAP:-40}"; TRACKS="${TRACKS:-legacy modern structured}"
BASELINE="${BASELINE:-$(ls -td runs/baseline-*/ 2>/dev/null | head -1)}"; BASELINE="${BASELINE%/}"
venv="${MEL_VENV:-$HOME/mel-venv}"
out="runs/m2-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p "$out"
exec > >(tee "$out/log.txt") 2>&1
"$venv/bin/pip" install -q -e '.[retro,test]' || exit 1
export PATH="$venv/bin:$PATH"
./legacy/fetch_legacy.sh > /dev/null || exit 1
nt=/sys/devices/system/cpu/intel_pstate/no_turbo
turbo="unknown"; [ -r $nt ] && { [ "$(cat $nt)" = 1 ] && turbo=off || turbo=ON; }
echo "CPU turbo: $turbo"
if [ "$turbo" = ON ] && [ -z "${ALLOW_TURBO:-}" ]; then
  echo "Turbo is on: turn it off first (echo 1 | sudo tee $nt) or set ALLOW_TURBO=1"; exit 3
fi
echo "M2 run $out  gens=$GENS workers=$WORKERS cap=${CAP}min tracks=[$TRACKS] baseline=$BASELINE  cpu=$(python -c 'from mel.evolution.budget import read_cpu_temp as r;print(r())')C"

# 1. Obstacle study on the M1 runs (replays only, a few minutes).
if [ -n "$BASELINE" ]; then
  for kind in modern legacy structured; do
    [ -f "$BASELINE/train-$kind.json" ] || continue
    rd=$(python -c "import json;print(json.load(open('$BASELINE/train-$kind.json'))['run_dir'])")
    echo "== obstacle study x 1280-1407, M1 $kind ($rd)"
    mel --json deaths "$rd" --x-min 1280 --x-max 1407 --limit 24 --crossers 24 --out "$out/obstacle-$kind" \
      > "$out/obstacle-$kind.json" 2> "$out/obstacle-$kind.log" || echo "obstacle study $kind FAILED (see log)"
  done
fi

# 2. M2 training per track.
for kind in $TRACKS; do
  cfg=configs/m2_$kind.yaml
  echo "== train M2 $kind ($GENS generations, $WORKERS workers, cap $CAP min)"
  mel --json train --config $cfg --generations "$GENS" --workers "$WORKERS" --pause-c 85 --resume-c 75 \
      --max-minutes "$CAP" --runs-dir "$out/train" > "$out/train-$kind.json" || { echo "train $kind FAILED"; continue; }
  rd=$(python -c "import json;print(json.load(open('$out/train-$kind.json'))['run_dir'])")
  mel report "$rd" > /dev/null
  for champ in best generalist; do
    [ -f "$rd/champions/$champ.pkl.gz" ] || continue
    mel evaluate --config $cfg --agent "$rd/champions/$champ.pkl.gz" --out "$out/eval-$kind-$champ.json" 2> "$out/eval-$kind-$champ.log"
  done
  mel replay --config $cfg --agent "$rd/champions/best.pkl.gz" --state YoshiIsland2Yellow --video "$out/champion-$kind-yi2.mp4" > /dev/null
  if [ -n "$BASELINE" ] && [ -f "$BASELINE/train-$kind.json" ]; then
    m1=$(python -c "import json;print(json.load(open('$BASELINE/train-$kind.json'))['run_dir'])")/champions/best.pkl.gz
    mel evaluate --config $cfg --agent "$m1" --out "$out/eval-$kind-m1.json" 2> "$out/eval-$kind-m1.log"
    for champ in best generalist; do
      [ -f "$out/eval-$kind-$champ.json" ] && mel compare "$out/eval-$kind-m1.json" "$out/eval-$kind-$champ.json" > "$out/compare-$kind-$champ-vs-m1.txt"
    done
  fi
done

python - "$out" <<'PY' | tee "$out/SUMMARY.txt"
import json, os, sys
out = sys.argv[1]
def load(p):
    try: return json.load(open(p))
    except Exception as e: return {"_error": repr(e)}
print("M2 summary", out)
for kind in ("modern", "legacy", "structured"):
    o = load(f"{out}/obstacle-{kind}.json")
    if "_error" not in o:
        print(f"obstacle {kind}: {o['episodes_in_range']} deaths in range, {o['crossers']} crossed; window {o['crossing_window']}; "
              f"jump {o['jump']}; cause {o['cause']}; spin {o['spin_share']} run {o['run_share']}; states saved {len(o['saved_states'])}")
for kind in ("legacy", "modern", "structured"):
    t = load(f"{out}/train-{kind}.json")
    if "_error" in t: continue
    rd = t["run_dir"]
    m = [json.loads(l) for l in open(os.path.join(rd, "metrics.jsonl"))]
    th = [json.loads(l)["cpu_c"] for l in open(os.path.join(rd, "thermal.jsonl"))]
    th = [x for x in th if x is not None]
    print(f"train {kind}: {t['status']}, {t['generations_run']} gens, {t['seconds']} s, best {t['best_fitness']}, "
          f"max progress every 5th gen {[x['max_progress'] for x in m][::5]}, completions in {sum(x['completion_rate'] > 0 for x in m)} gens")
    print(f"  safety: cpu max {max(th) if th else None}C over {len(th)} samples, pauses {t['budget'].get('thermal_pause_minutes')} min, "
          f"aborted genomes {t.get('aborted_genomes')}, failures {sum(x['failures'] for x in m)}")
    print(f"  generalist: {t.get('generalist')}")
    for champ in ("best", "generalist", "m1"):
        e = load(f"{out}/eval-{kind}-{champ}.json")
        if "_error" in e: continue
        r = e["results"][0]
        for label, s in (("train levels", r["summary"]), ("test levels", r.get("summary_unseen"))):
            if s: print(f"  {champ:10s} [{label}]: completion {s.get('completion_rate')}, progress {s.get('progress_mean'):.0f} ± {s.get('progress_std'):.0f}, deaths {s.get('death_rate')}")
for f in sorted(os.listdir(out)):
    if f.startswith("compare-"):
        print(f); print(open(os.path.join(out, f)).read().strip())
PY
