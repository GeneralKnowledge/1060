#!/usr/bin/env bash
# People renderer benchmark: 3D figures vs baked body sheets, same scene, camera and people, on this machine's GPU.
# usage: tools/run_people_bench.sh <assets dir> [godot binary]
#   <assets dir> holds kit/kit.glb, kit/bodies/{atlas.png,bodies.json} and data/{world,months,weeks}.json
#   (the people atlas is a private-use asset: it is not in this repo, see ASSET_PROVENANCE.md).
# Needs a display on the GPU (DISPLAY set, X running on the NVIDIA card). Each BENCH line names the GPU it ran on:
# "llvmpipe" or "SwiftShader" means software rendering, not a GPU result.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ASSETS="$(cd "$1" && pwd)"
GODOT="${2:-godot}"
OUT="$HERE/build/people_bench/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT" "$HERE/kit/bodies" "$HERE/data"
cp "$ASSETS/kit/kit.glb" "$HERE/kit/"
cp "$ASSETS"/kit/bodies/atlas.png "$ASSETS"/kit/bodies/bodies.json "$HERE/kit/bodies/"
cp "$ASSETS"/data/*.json "$HERE/data/"
if [ -z "${DISPLAY:-}" ]; then echo "no DISPLAY: start X on the GPU first (results would be software)"; exit 2; fi
"$GODOT" --headless --path "$HERE" --import > "$OUT/import.log" 2>&1 || true
for size in 120 520; do                     # 120 m: close view; 520 m: the whole village
  for n in 0 100 1000 5000; do
    for mode in figures sprites; do
      for iso in "" "--isolate"; do
        line=$(timeout 600 "$GODOT" --rendering-driver opengl3 --resolution 1600x1000 --path "$HERE" -- \
          --people=$mode --bench=$n --size=$size $iso --frames=120 2>&1 | grep '^BENCH {' || echo 'BENCH {"error":"no result"}')
        echo "$mode $n size=$size ${iso:-full} $line" | tee -a "$OUT/bench.txt"
      done
    done
  done
done
echo "results: $OUT/bench.txt"
