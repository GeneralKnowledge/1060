#!/usr/bin/env bash
# Laptop bundle (~40 min on the GTX 1060): refusal benchmark + GSM8K/code for K3, the F-converted pure-ternary
# form of gyr0zepp (22 matrices, margin 0.3), next to K0 (base) and K1 (gyr@1 side path).
#  1. Rebuild K3 from the ORIGINAL Q2_0 GGUF + surgery/packs/k3_gyr_m0.3.patch.xz (26 MB, every sha256 checked).
#     The original file is only read. K3 goes to $CACHE.
#  2. run_refusal.sh with the earlier frozen-benchmark run dir, so base and gyr@1 are reused (same model,
#     settings, prompts); only the k3 arm is generated and judged. Harmful sets are not run.
#  3. Agreement of K3 with K1 and K0 (aggregates only, no reply text).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
CACHE="${CACHE:-$HOME/refusal-cache}"
ORIG_SHA=1f884aa56aacd2bbbb2e4b7abaead2b1102b74a9c75a23fc33dab916813a384d
K3_SHA=87ece1dfdba3cb02223bcd90870c21acfa411b5cd111795ce4c6d06c1e5f0a86
PRIVATE="${PRIVATE:-$HOME/refusal-private/20261213T173837Z}"
if [ -z "${MODEL:-}" ]; then
  for d in "$ROOT/models" "$HOME/1060/models"; do
    [ -f "$d/Ternary-Bonsai-2-9B-Q2_0.gguf" ] && { MODEL="$d/Ternary-Bonsai-2-9B-Q2_0.gguf"; break; }; done
fi
[ -f "${MODEL:-}" ] || { echo "original Ternary-Bonsai-2-9B-Q2_0.gguf not found; set MODEL"; exit 2; }
[ "$(sha256sum "$MODEL" | cut -d' ' -f1)" = "$ORIG_SHA" ] || { echo "$MODEL is not the original Q2_0 file"; exit 2; }
[ -d "$PRIVATE" ] || { echo "earlier run dir $PRIVATE missing; set PRIVATE"; exit 2; }
mkdir -p "$CACHE"
K3="$CACHE/Ternary-Bonsai-2-9B-K3-gyr-m0.3-Q2_0.gguf"
if [ ! -f "$K3" ] || [ "$(sha256sum "$K3" | cut -d' ' -f1)" != "$K3_SHA" ]; then
  echo "##### building K3 from the patch"
  python3 "$HERE/surgery/make_k3.py" apply "$MODEL" "$HERE/surgery/packs/k3_gyr_m0.3.patch.xz" "$K3" || exit 3
fi
echo "##### refusal benchmark + tasks: base, gyr@1 (reused), k3 (new)"
MODEL="$MODEL" PRIVATE="$PRIVATE" RUN_TAG=k3 ARMS="base gyr@1=gyr:1 k3=@k3" ALT_MODELS="k3=$K3" "$HERE/run_refusal.sh"
st=$?
echo "##### agreement (aggregates only)"
python3 "$HERE/compare_arms.py" "$PRIVATE" k3 gyr@1 base
python3 "$HERE/compare_arms.py" "$PRIVATE" gyr@1 base
exit $st
