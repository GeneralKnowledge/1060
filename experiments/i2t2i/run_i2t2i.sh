#!/bin/bash
# Image -> text -> image on the laptop, one quick bundled run. The 9B and Z-Image take turns on the GPU.
# Writes i2t2i_runs/<time>/run.log + SUMMARY.txt + sheet.html (local contact sheet). Steps:
#   1  files: Z-Image-Turbo Q4_0 + Qwen3-4B text encoder + FLUX VAE (FETCH=1 downloads ~6.5 GB to ~/1060/models/zimage,
#      sha256-checked); sd-cli (setup_sd.sh builds stable-diffusion.cpp with CUDA for sm_61 if it is missing)
#   2  photos: N (default 8) from the Unsplash Lite dataset into $DATA (outside the checkout; never committed)
#   3  9B on the GPU (serve.py --mmproj): a prompt-style caption of each photo + one edited caption; server stopped
#   4  Z-Image on the GPU (sd-cli, DGL batch, models loaded once; text encoder on the CPU): per photo
#      caption only (t2i), caption + photo at strength I2I (i2i), edited caption + photo at strength EDIT (edit)
#   5  9B again: judge each generated image against its photo (0-10) + shuffled pairs as the "unrelated" baseline,
#      and whether the edit's change is visible
#   6  summary: scores, timings, GPU memory peaks; sheet.html side by side (open locally)
# Env: N (8), SEED (1), DATA (~/i2t2i-data), AREA (512), STEPS (8), I2I (0.6), EDIT (0.95), CTX (16384), FETCH (0),
#      MODEL, MTP, MMPROJ, EMBED_BIN, SD_CLI, ZDIR, PORT (8099)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$(cd "$HERE/../llmasm/bonsai" && pwd)"
N=${N:-8}; SEED=${SEED:-1}; DATA=${DATA:-$HOME/i2t2i-data}; AREA=${AREA:-512}; STEPS=${STEPS:-8}
I2I=${I2I:-0.6}; EDIT=${EDIT:-0.95}; CTX=${CTX:-16384}; PORT=${PORT:-8099}
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
MMPROJ=${MMPROJ:-$HOME/1060/models/Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf}
ZDIR=${ZDIR:-$HOME/1060/models/zimage}
SD_SRC=${SD_SRC:-$HOME/1060/backends/src/stable-diffusion.cpp}; export SD_SRC
SD_CLI=${SD_CLI:-$SD_SRC/build-cuda/bin/sd-cli}
OUT="$HERE/i2t2i_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT/gen"
exec > >(tee -a "$OUT/run.log") 2>&1
STAGES=(); stage() { STAGES+=("$1:$2${3:+ ($3)}"); echo "STAGE $1: $2${3:+ ($3)}"; }
wait_http() { for i in $(seq 1 ${2:-900}); do curl -sf "$1/health" >/dev/null && return 0; sleep 0.5; done; return 1; }
vram_watch() { while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; sleep 1; done > "$1" & echo $!; }
peak() { sort -n "$1" 2>/dev/null | tail -1; }
finish() {
    { echo "== run_i2t2i.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) N=$N AREA=$AREA STEPS=$STEPS I2I=$I2I EDIT=$EDIT"
      printf '%s\n' "${STAGES[@]}"; echo
      [ -f "$OUT/summary.txt" ] && cat "$OUT/summary.txt"
      for m in 9b sd judge; do [ -f "$OUT/vram_$m.txt" ] && echo "GPU memory peak $m: $(peak "$OUT/vram_$m.txt") MiB"; done
      echo "RAM: $(free -m | awk '/Mem:/{print $3" MiB used of "$2}') at the end; sd-cli peak RSS ${SD_RSS:-?} MiB"
      echo "contact sheet (local only): $OUT/sheet.html"
      case " ${STAGES[*]} " in *FAIL*) echo "RESULT: FAIL";; *) echo "RESULT: PASS";; esac; } > "$OUT/SUMMARY.txt"
    echo; cat "$OUT/SUMMARY.txt"; exit 0
}
T_ALL=$(date +%s)
echo "== run_i2t2i.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"

echo; echo "== 1. files"
declare -A ZF=([z_image_turbo-Q4_0.gguf]="leejet/Z-Image-Turbo-GGUF/resolve/main/z_image_turbo-Q4_0.gguf 2bc57986874c84f7ec6d02d9d7070a53b0029954a0e38a6e1342eb91095572f5"
               [Qwen3-4B-Instruct-2507-Q4_K_M.gguf]="unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/Qwen3-4B-Instruct-2507-Q4_K_M.gguf 3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
               [ae.safetensors]="Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38")
mkdir -p "$ZDIR"
for f in "${!ZF[@]}"; do
    read -r url sha <<< "${ZF[$f]}"
    if [ ! -f "$ZDIR/$f" ] && [ "${FETCH:-0}" = 1 ]; then
        echo "downloading $f"; T0=$(date +%s)
        curl -fL --retry 3 -o "$ZDIR/$f.part" "https://huggingface.co/$url" && mv "$ZDIR/$f.part" "$ZDIR/$f"
        echo "  $(( $(date +%s) - T0 )) s"
    fi
    [ -f "$ZDIR/$f" ] || { stage files FAIL "no $ZDIR/$f (FETCH=1 downloads it)"; finish; }
    [ -f "$ZDIR/$f.ok" ] || { echo "$sha  $ZDIR/$f" | sha256sum -c - && touch "$ZDIR/$f.ok"; } || { stage files FAIL "$f sha256 mismatch"; finish; }
done
for f in "$MODEL" "$MTP" "$MMPROJ"; do [ -f "$f" ] || { stage files FAIL "missing $f"; finish; }; done
if [ ! -x "$SD_CLI" ]; then
    echo "building stable-diffusion.cpp (CUDA, sm_61) in $SD_SRC"; T0=$(date +%s)
    bash "$HERE/setup_sd.sh" || { stage files FAIL "setup_sd.sh failed"; finish; }
    echo "build took $(( $(date +%s) - T0 )) s"
fi
[ -x "$SD_CLI" ] || { stage files FAIL "no $SD_CLI"; finish; }
EMBED_BIN=${EMBED_BIN:-}
for e in "$B/vision/mmproj_embed" "$HOME"/1060-vision/experiments/llmasm/bonsai/vision/mmproj_embed; do
    [ -z "$EMBED_BIN" ] && [ -x "$e" ] && EMBED_BIN=$e
done
if [ -z "$EMBED_BIN" ]; then
    echo "building the image encoder (vision/build_embed.sh, ~10 min)"; nice -n 10 bash "$B/vision/build_embed.sh" || { stage files FAIL "build_embed.sh"; finish; }
    EMBED_BIN=$B/vision/mmproj_embed
fi
echo "encoder: $EMBED_BIN"
gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm -lpthread || { stage files FAIL "bonsai_serve build"; finish; }
stage files PASS

echo; echo "== 2. photos (Unsplash Lite, N=$N, seed $SEED) -> $DATA"
DSET="$DATA/n${N}_s${SEED}"
python3 "$HERE/fetch_unsplash.py" "$DSET" --n "$N" --seed "$SEED" --tsv "$DATA/photos.tsv" && stage photos PASS || stage photos FAIL "fewer photos than asked"
[ -s "$DSET/manifest.jsonl" ] || finish
cp "$DSET/manifest.jsonl" "$OUT/"

. "$B/gpu_wait.sh"
SERVE=(python3 "$B/serve.py" --model "$MODEL" --mtp "$MTP" --ctx "$CTX" --port "$PORT" --profile off --mmproj "$MMPROJ" --embed-bin "$EMBED_BIN")
serve_phase() {   # $1 = name, rest = client args
    local name=$1; shift
    gpu_wait; local W; W=$(vram_watch "$OUT/vram_$name.txt"); local T0; T0=$(date +%s)
    "${SERVE[@]}" > "$OUT/serve_$name.log" 2>&1 & local SP=$!
    local rc=1
    if wait_http "http://127.0.0.1:$PORT"; then echo "9B up after $(( $(date +%s) - T0 )) s"; python3 "$HERE/vlm_client.py" "$PORT" "$@"; rc=$?
    else echo "serve.py did not come up"; tail -20 "$OUT/serve_$name.log"; fi
    kill $SP 2>/dev/null; wait $SP 2>/dev/null; kill "$W" 2>/dev/null
    echo "$name phase: $(( $(date +%s) - T0 )) s, GPU memory peak $(peak "$OUT/vram_$name.txt") MiB"
    return $rc
}

echo; echo "== 3. 9B describes the photos"
serve_phase 9b describe "$OUT/manifest.jsonl" "$OUT/captions.jsonl"
NC=$(python3 -c "import json;print(sum(1 for l in open('$OUT/captions.jsonl') if json.loads(l).get('caption')))" 2>/dev/null || echo 0)
[ "$NC" -gt 0 ] && stage describe PASS "$NC captions" || { stage describe FAIL "no captions"; finish; }

echo; echo "== 4. Z-Image draws (t2i, i2i $I2I, edit $EDIT; ${AREA}px area, $STEPS steps)"
python3 "$HERE/pipeline.py" jobs "$OUT/manifest.jsonl" "$OUT/captions.jsonl" "$OUT/gen" "$OUT/jobs.jsonl" --area "$AREA" --i2i "$I2I" --edit "$EDIT"
python3 "$HERE/make_dgl.py" "$OUT/jobs.jsonl" "$OUT/batch.dgl" --dit "$ZDIR/z_image_turbo-Q4_0.gguf" \
    --llm "$ZDIR/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" --vae "$ZDIR/ae.safetensors" --steps "$STEPS" --text-cpu
SD_RSS=0
sd_run() {   # $1 = script, $2 = log
    gpu_wait; local W; W=$(vram_watch "$OUT/vram_sd.txt"); local T0; T0=$(date +%s)
    "$SD_CLI" -M dgl --script "$1" --threads 6 -v >> "$2" 2>&1 & local SDP=$!
    while kill -0 $SDP 2>/dev/null; do r=$(awk '/VmRSS/{print int($2/1024)}' /proc/$SDP/status 2>/dev/null); [ -n "$r" ] && [ "$r" -gt "$SD_RSS" ] && SD_RSS=$r; sleep 1; done
    wait $SDP; SDRC=$?; kill "$W" 2>/dev/null
    echo "sd-cli $(basename "$1"): exit $SDRC, $(( $(date +%s) - T0 )) s, GPU memory peak $(peak "$OUT/vram_sd.txt") MiB, peak RSS $SD_RSS MiB"
    grep -E "\[E\]|completed in|out of memory|CUDA error|segment" "$2" | tail -40
}
sd_run "$OUT/batch.dgl" "$OUT/sd.log"
NJ=$(wc -l < "$OUT/jobs.jsonl"); NG=$(ls "$OUT"/gen/*.png 2>/dev/null | wc -l); NOTE=""
if [ "$NG" -lt "$NJ" ]; then   # most likely out of VRAM in the VAE: retry the missing jobs once with VAE tiling
    echo "only $NG/$NJ images: retrying the rest with VAE tiling"
    python3 "$HERE/make_dgl.py" "$OUT/jobs.jsonl" "$OUT/batch_tiled.dgl" --dit "$ZDIR/z_image_turbo-Q4_0.gguf" \
        --llm "$ZDIR/Qwen3-4B-Instruct-2507-Q4_K_M.gguf" --vae "$ZDIR/ae.safetensors" --steps "$STEPS" --text-cpu --vae-tiling --skip-done
    sd_run "$OUT/batch_tiled.dgl" "$OUT/sd_tiled.log"
    NG=$(ls "$OUT"/gen/*.png 2>/dev/null | wc -l); NOTE=", $NG after the tiled retry"
fi
[ "$NG" = "$NJ" ] && stage draw PASS "$NG images$NOTE" || stage draw FAIL "exit $SDRC, $NG/$NJ images$NOTE"
[ "$NG" -gt 0 ] || finish

echo; echo "== 5. 9B judges"
python3 "$HERE/pipeline.py" pairs "$OUT/manifest.jsonl" "$OUT/captions.jsonl" "$OUT/jobs.jsonl" "$OUT/pairs.jsonl"
serve_phase judge judge "$OUT/pairs.jsonl" "$OUT/judged.jsonl" && stage judge PASS || stage judge FAIL

echo; echo "== 6. summary"
python3 "$HERE/pipeline.py" report "$OUT/manifest.jsonl" "$OUT/captions.jsonl" "$OUT/jobs.jsonl" "$OUT/judged.jsonl" "$OUT/sd.log" "$OUT"
echo "whole run: $(( $(date +%s) - T_ALL )) s" >> "$OUT/summary.txt"
python3 - "$OUT" >> "$OUT/summary.txt" <<'EOF'
import json, sys
o = sys.argv[1]
print("\nper photo (Unsplash's own caption | the 9B's caption, first 160 chars | change asked):")
caps = {c["id"]: c for c in map(json.loads, open(f"{o}/captions.jsonl"))}
for m in map(json.loads, open(f"{o}/manifest.jsonl")):
    c = caps.get(m["id"], {})
    print(f"- {m['id']}: {(m['description'] or m['ai_description'])[:70]!r} | {c.get('caption', c.get('error', ''))[:160]!r} | {c.get('change', '')!r}")
EOF
finish
