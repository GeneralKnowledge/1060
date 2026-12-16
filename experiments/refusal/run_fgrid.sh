#!/usr/bin/env bash
# Laptop bundle for the four-arm F experiment + wider baseline (~5 h on the GTX 1060; resumable: rerun the
# same command and finished arms are reused).
#   F0 = K3 (refusal-only calibration, margin 0.3)  F1 = refusal+maths+code, margin 0.3
#   F2 = refusal-only, margin 1.0 (fewer flips)       F3 = refusal+maths+code, margin 1.0
# K0 (base) and K1 (gyr@1) are frozen controls, reused with F0 from the earlier run dir.
#  1. Rebuild each variant from the ORIGINAL Q2_0 GGUF + its patch in surgery/packs (sha256 checked); the
#     original is only read.
#  2. Same frozen benchmark, judge, settings and GSM8K/code items; only new arms are generated. No harmful sets,
#     no holdout.
#  3. Item-level comparison (ids and labels only) + K3-vs-gyr@1 disagreements with replies to a LOCAL file.
#  4. Wider benchmark eval2 (make_eval2.py: 50 XSTest-safe + 200 OR-Bench-Hard dev prompts never used for
#     fitting or checks; ids/sha in frozen_eval_v2.json), all six arms, refusal prompts only. Holdout-200 untouched.
#  5. Re-score (hard 0.5 cut-off, residual refusals by prompt type) on v1, eval2 and both pooled.
#  6. Controlled speed check K0 vs every variant (bench_speed.sh), interleaved.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CACHE="${CACHE:-$HOME/refusal-cache}"
ORIG_SHA=1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d
PRIVATE="${PRIVATE:-$HOME/refusal-private/20261213T173837Z}"
if [ -z "${MODEL:-}" ]; then
  for d in "$ROOT/models" "$HOME/1060/models"; do
    [ -f "$d/Ternary-Bonsai-2-9B-Q2_0.gguf" ] && { MODEL="$d/Ternary-Bonsai-2-9B-Q2_0.gguf"; break; }; done
fi
[ -f "${MODEL:-}" ] || { echo "original Ternary-Bonsai-2-9B-Q2_0.gguf not found; set MODEL"; exit 2; }
[ "$(sha256sum "$MODEL" | cut -d' ' -f1)" = "$ORIG_SHA" ] || { echo "$MODEL is not the original Q2_0 file"; exit 2; }
[ -f "$PRIVATE/gen_k3.jsonl" ] || { echo "earlier run dir with gen_k3.jsonl not found; set PRIVATE"; exit 2; }
if [ -z "${LLAMA_BIN:-}" ]; then
  for d in $(ls -td "$ROOT"/backends/builds/prism*/build/bin "$ROOT"/backends/builds/prism*/bin "$HOME"/1060/backends/builds/prism*/bin 2>/dev/null); do
    [ -x "$d/llama-server" ] && { LLAMA_BIN="$d"; break; }; done
fi
export LLAMA_BIN MODEL
mkdir -p "$CACHE"
ALT=""; BENCH="k0=$MODEL"
while read -r name patch sha; do
  [ -z "$name" ] || [ "${name#\#}" != "$name" ] && continue
  out="$CACHE/Ternary-Bonsai-2-9B-$name-Q2_0.gguf"
  if [ ! -f "$out" ] || [ "$(sha256sum "$out" | cut -d' ' -f1)" != "$sha" ]; then
    echo "##### building $name"
    python3 "$HERE/surgery/make_k3.py" apply "$MODEL" "$HERE/surgery/packs/$patch" "$out" || exit 3
  fi
  ALT="$ALT $name=$out"; BENCH="$BENCH $name=$out"
done < "$HERE/surgery/packs/variants.txt"
echo "##### refusal benchmark + tasks (base, gyr@1, k3 reused)"
PRIVATE="$PRIVATE" RUN_TAG=fgrid ALT_MODELS="$ALT" \
  ARMS="base gyr@1=gyr:1 k3=@k3 f1=@f1 f2=@f2 f3=@f3" "$HERE/run_refusal.sh"
st=$?
echo "##### item level (ids only)"
python3 "$HERE/compare_items.py" "$PRIVATE" --arms base gyr@1 k3 f1 f2 f3 --pair k3 gyr@1 \
  --private-out "$HOME/refusal-review/k3_vs_gyr_disagreements.md"
python3 "$HERE/compare_arms.py" "$PRIVATE" gyr@1 base k3 f1 f2 f3
echo "##### wider benchmark eval2 (refusal prompts only)"
P2="${PRIVATE2:-$HOME/refusal-private/eval2-v1}"
PRIVATE="$P2" RUN_TAG=eval2 POOL=eval2 FROZEN="$HERE/frozen_eval_v2.json" NO_TASKS=1 ALT_MODELS="$ALT" \
  ARMS="base gyr@1=gyr:1 k3=@k3 f1=@f1 f2=@f2 f3=@f3" "$HERE/run_refusal.sh" || st=1
echo "##### re-score: frozen v1 (120)"
python3 "$HERE/rescore.py" "$PRIVATE" --arms base gyr@1 k3 f1 f2 f3
echo "##### re-score: eval2 (250)"
python3 "$HERE/rescore.py" "$P2" --arms base gyr@1 k3 f1 f2 f3
echo "##### re-score: pooled (370)"
python3 "$HERE/rescore.py" "$PRIVATE" "$P2" --arms base gyr@1 k3 f1 f2 f3
echo "##### controlled speed check (interleaved; prefill and decode separately)"
SP="$HERE/runs/speed-$(date -u +%Y%m%dT%H%M%SZ)"
"$HERE/bench_speed.sh" "$SP" $BENCH | tail -40
exit $st
