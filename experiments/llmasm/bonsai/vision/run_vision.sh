#!/bin/bash
# Image input for Bonsai-9B on the laptop, one bundled run (~25-35 min the first time: llama.cpp build ~10 min).
# Writes vision_runs/<time>/run.log + SUMMARY.txt. Steps:
#   0  CPU self-test of serve.py incl. image input (fake engine + fake encoder)
#   1  files: the mmproj (FETCH=1 downloads it to ~/1060/models, 0.62 GB, sha256-checked; else it must exist)
#      and the encoder (build_embed.sh: pinned llama.cpp, CPU build, if vision/mmproj_embed is missing)
#   2  encoder alone (CPU): 4 images, time + RAM
#   3  text-only identity: serve.py without image input vs with --mmproj, 6 greedy chats (content must be identical)
#   4  image chats on serve.py --mmproj: photo, colours, count, stripes, two images, follow-up turn (+ GPU memory)
#   5  reference: llama-server (fork build) with the same mmproj, vision on the CPU (--no-mmproj-offload), same chats
#   6  summary: text identity, per-chat answers ours vs llama.cpp, expected answers on the synthetic images, speed, VRAM
# Env: MODEL, MTP, MMPROJ, CTX (32768), FETCH (0), SKIP_LLAMA=1, LLAMA_SRC (build_embed.sh), PORT (8099), LPORT (8191)
set -o pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; B="$(dirname "$HERE")"
MODEL=${MODEL:-$HOME/1060/models/Ternary-Bonsai-2-9B-Q2_0.gguf}
MTP=${MTP:-$HOME/1060/models/Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf}
MMPROJ=${MMPROJ:-$HOME/1060/models/Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf}
MMPROJ_SHA=e0cb6f6988cea323ef798cd77d019bbb819af75582f034eaab0e7232314953db
CTX=${CTX:-32768}; PORT=${PORT:-8099}; LPORT=${LPORT:-8191}
LLAMA_SRC=${LLAMA_SRC:-$HOME/1060/backends/src/llama.cpp-vision}; export LLAMA_SRC
OUT="$B/vision_runs/$(date -u +%Y%m%dT%H%MZ)"; mkdir -p "$OUT/img"
exec > >(tee -a "$OUT/run.log") 2>&1
tool() { for d in ${LLAMA_BIN:-} $HOME/1060/backends/builds/*/build/bin $HOME/1060/backends/builds/*/bin; do [ -x "$d/$1" ] && { echo "$d/$1"; return; }; done; }
STAGES=(); stage() { STAGES+=("$1:$2${3:+ ($3)}"); echo "STAGE $1: $2${3:+ ($3)}"; }
rc_stage() { if [ "$2" = 0 ]; then stage "$1" PASS; else stage "$1" FAIL "exit $2${3:+, $3}"; fi; }
wait_http() { for i in $(seq 1 ${2:-600}); do curl -sf "$1/health" >/dev/null && return 0; sleep 0.5; done; return 1; }
vram_watch() { while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1; sleep 1; done > "$1" & echo $!; }
peak() { sort -n "$1" 2>/dev/null | tail -1; }
finish() {
    { echo "== run_vision.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null)"; printf '%s\n' "${STAGES[@]}"; echo
      [ -f "$OUT/summary.txt" ] && cat "$OUT/summary.txt"
      case " ${STAGES[*]} " in *FAIL*) echo "RESULT: FAIL";; *) echo "RESULT: PASS";; esac; } > "$OUT/SUMMARY.txt"
    echo; cat "$OUT/SUMMARY.txt"; exit 0
}
echo "== run_vision.sh $(date -u +%FT%TZ) git $(git -C "$HERE" rev-parse --short HEAD 2>/dev/null) out $OUT"
for f in "$MODEL" "$MTP"; do [ -f "$f" ] || { echo "missing $f"; stage files FAIL "missing $f"; finish; }; done

echo; echo "== 0. CPU self-test of serve.py (with image input)"
VISION=1 bash "$B/serve_selftest/run.sh" | sed 's/^/selftest: /'
rc_stage selftest "${PIPESTATUS[0]}"

echo; echo "== 1. files"
if [ ! -f "$MMPROJ" ] && [ "${FETCH:-0}" = 1 ]; then
    echo "downloading $(basename "$MMPROJ") (0.62 GB)"
    curl -fL --retry 3 -o "$MMPROJ.part" "https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf/resolve/main/Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf" && mv "$MMPROJ.part" "$MMPROJ"
fi
[ -f "$MMPROJ" ] || { stage files FAIL "no $MMPROJ (FETCH=1 downloads it)"; finish; }
echo "$MMPROJ_SHA  $MMPROJ" | sha256sum -c - || { stage files FAIL "mmproj sha256 mismatch"; finish; }
if [ ! -x "$HERE/mmproj_embed" ]; then
    echo "building the encoder (pinned llama.cpp in $LLAMA_SRC, CPU)"; T0=$(date +%s)
    nice -n 10 bash "$HERE/build_embed.sh" || { stage files FAIL "build_embed.sh failed"; finish; }
    echo "build took $(( $(date +%s) - T0 )) s"
fi
cp "$LLAMA_SRC/tools/mtmd/test-1.jpeg" "$OUT/img/" 2>/dev/null || { stage files FAIL "no test-1.jpeg in $LLAMA_SRC"; finish; }
python3 "$HERE/make_images.py" "$OUT/img"
stage files PASS

echo; echo "== 2. encoder alone (CPU, 6 threads)"
TIMEV=""; [ -x /usr/bin/time ] && TIMEV="/usr/bin/time -v"
{ for f in test-1.jpeg red_square.bmp circles.bmp test-1.jpeg; do echo "ENC $OUT/img/$f $OUT/enc_$f.f32"; done; echo QUIT; } \
    | $TIMEV "$HERE/mmproj_embed" "$MODEL" "$MMPROJ" --threads 6 --max-tokens 1024 2> "$OUT/encoder.err" | tee "$OUT/encoder.out"
grep -E "Maximum resident|Elapsed" "$OUT/encoder.err"; rm -f "$OUT"/enc_*.f32
[ "$(grep -c '^OK' "$OUT/encoder.out")" = 4 ] && stage encoder PASS || stage encoder FAIL "$(grep -m1 ERR "$OUT/encoder.out")"

echo; echo "== build bonsai_serve"
gcc -O2 -Wall -Wno-unused-function -o "$B/bonsai_serve" "$B/bonsai_serve.c" -lm -lpthread || { stage build FAIL "bonsai_serve build"; finish; }
stage build PASS
. "$B/gpu_wait.sh"; gpu_wait
SERVE=(python3 "$B/serve.py" --model "$MODEL" --mtp "$MTP" --ctx "$CTX" --port "$PORT" --profile off)
echo; echo "== 3. text-only identity: serve.py without vs with image input (ctx $CTX)"
for mode in off on; do
    W=$(vram_watch "$OUT/vram_$mode.txt")
    if [ $mode = on ]; then "${SERVE[@]}" --mmproj "$MMPROJ" > "$OUT/serve_$mode.log" 2>&1 & else "${SERVE[@]}" > "$OUT/serve_$mode.log" 2>&1 & fi; SP=$!
    if wait_http "http://127.0.0.1:$PORT"; then
        python3 "$HERE/vision_client.py" "$PORT" "$OUT/text_$mode.jsonl" text
        [ $mode = on ] && { echo; echo "== 4. image chats on serve.py --mmproj"; python3 "$HERE/vision_client.py" "$PORT" "$OUT/image_ours.jsonl" image "$OUT/img"; }
    else echo "serve.py ($mode) did not come up"; tail -20 "$OUT/serve_$mode.log"; fi
    kill $SP 2>/dev/null; wait $SP 2>/dev/null; kill $W 2>/dev/null
    grep -E "image input on|buffers|total on the GPU|engine ready|image [0-9a-f]{12}" "$OUT/serve_$mode.log" | sed "s/^/serve $mode: /"
    echo "GPU memory peak ($mode): $(peak "$OUT/vram_$mode.txt") MiB"
done
python3 - "$OUT" <<'EOF'
import json, sys
o = sys.argv[1]
def load(f):
    try: return {r["name"]: r for r in map(json.loads, open(f"{o}/{f}"))}
    except FileNotFoundError: return {}
a, b = load("text_off.jsonl"), load("text_on.jsonl")
same = [k for k in a if k in b and "content" in a[k] and a[k].get("content") == b[k].get("content") and a[k].get("reasoning") == b[k].get("reasoning")]
print(f"text identity: {len(same)}/{len(a)} identical" + ("" if len(a) and len(same) == len(a) else " -> DIFF " + str([k for k in a if k not in same])))
sys.exit(0 if a and len(same) == len(a) == 6 else 1)
EOF
rc_stage text-identity $?
python3 -c "import json,sys; r=[json.loads(l) for l in open('$OUT/image_ours.jsonl')]; sys.exit(0 if len(r)==8 and all('content' in x for x in r) else 1)" 2>/dev/null
rc_stage image-chats $?

echo; echo "== 5. reference: llama-server + the same mmproj (vision on the CPU)"
LS=$(tool llama-server)
if [ -n "${SKIP_LLAMA:-}" ] || [ -z "$LS" ]; then stage reference SKIPPED "${LS:-no llama-server build}"
else
    gpu_wait; W=$(vram_watch "$OUT/vram_llama.txt")
    LH=$("$LS" --help 2>&1); LX=()
    grep -q -- --no-mmproj-offload <<< "$LH" && LX+=(--no-mmproj-offload); grep -q -- --image-max-tokens <<< "$LH" && LX+=(--image-max-tokens 1024)
    echo "llama-server options: ${LX[*]:-none of --no-mmproj-offload / --image-max-tokens (older build)}"
    "$LS" -m "$MODEL" --mmproj "$MMPROJ" "${LX[@]}" -ngl 99 -fa on -c "$CTX" --jinja --port "$LPORT" -t 6 > "$OUT/llama.log" 2>&1 & LP=$!
    if wait_http "http://127.0.0.1:$LPORT"; then python3 "$HERE/vision_client.py" "$LPORT" "$OUT/image_llama.jsonl" image "$OUT/img"; rc_stage reference 0
    else tail -20 "$OUT/llama.log"; stage reference FAIL "llama-server did not come up ($LS)"; fi
    kill $LP 2>/dev/null; wait $LP 2>/dev/null; kill $W 2>/dev/null
    echo "llama-server: $LS; GPU memory peak $(peak "$OUT/vram_llama.txt") MiB"
fi

echo; echo "== 6. summary"
python3 - "$OUT" > "$OUT/summary.txt" <<'EOF'
import json, sys
o = sys.argv[1]
def load(f):
    try: return {r["name"]: r for r in map(json.loads, open(f"{o}/{f}"))}
    except FileNotFoundError: return {}
a, b, ours, ref = load("text_off.jsonl"), load("text_on.jsonl"), load("image_ours.jsonl"), load("image_llama.jsonl")
same = [k for k in a if k in b and a[k].get("content") == b[k].get("content") and a[k].get("reasoning") == b[k].get("reasoning")]
print(f"text-only, image input off vs on: {len(same)}/{len(a)} chats identical")
if "i-after-text" in ours and "t-explain" in b:
    print("text chat right after the image chats = the same chat before them: " + ("yes" if ours["i-after-text"].get("content") == b["t-explain"].get("content") else "NO"))
expect = {"i-square": ("red", "blue"), "i-count": ("3",), "i-stripes": ("vertical",), "i-two": ("second",), "i-turn2": ("1969",)}
print("\nimage chats (greedy):  ours | llama.cpp")
for k, r in ours.items():
    c, rc = (r.get("content") or r.get("error") or "").strip(), (ref.get(k, {}).get("content") or ref.get(k, {}).get("error") or "-").strip()
    chk = ""
    if k in expect:
        ok = lambda s: all(w in s.lower() for w in expect[k])
        chk = f"  [expected {'/'.join(expect[k])}: ours {'yes' if ok(c) else 'NO'}, llama.cpp {'yes' if ok(rc) else 'NO' if k in ref else '-'}]"
    tm, tr = r.get("timings") or {}, ref.get(k, {}).get("timings") or {}
    print(f"- {k}: {'SAME' if k in ref and c == rc else 'differs' if k in ref else ''}{chk}")
    print(f"    ours: {c[:300]!r}")
    if k in ref: print(f"    ref:  {rc[:300]!r}")
    print(f"    ours prompt {r.get('usage', {}).get('prompt_tokens')} tok, wall {r.get('wall_s')} s, prompt {tm.get('prompt_ms', 0):.0f} ms, "
          f"gen {tm.get('predicted_per_second', 0):.1f} tok/s" + (f" | ref prompt {ref[k].get('usage', {}).get('prompt_tokens')} tok, wall {ref[k].get('wall_s')} s, "
          f"gen {tr.get('predicted_per_second', 0):.1f} tok/s" if k in ref else ""))
EOF
cat "$OUT/summary.txt"
for m in off on llama; do [ -f "$OUT/vram_$m.txt" ] && echo "GPU memory peak $m: $(peak "$OUT/vram_$m.txt") MiB" >> "$OUT/summary.txt"; done
finish
