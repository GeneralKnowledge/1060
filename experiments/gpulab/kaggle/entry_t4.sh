#!/bin/bash
# Kaggle entry for the gpulab T4 run (packed by push_kaggle.sh). Fetches the four 1060 branches at the
# commits pinned in PINS (sparse, shallow, public repo), then runs kaggle/run_t4.sh on both T4s.
set -uo pipefail
OUT=/kaggle/working/gpulab; [ -d /kaggle/working ] || OUT=$PWD/out/gpulab
mkdir -p "$OUT"; exec > >(tee -a "$OUT/entry.log") 2>&1
. ./PINS; cp PINS "$OUT/PINS"; echo "pins:"; cat PINS
SRC=/tmp/gpulab-src; mkdir -p "$SRC"
fetch() {   # fetch <name> <sha> <sparse paths...>
  local name=$1 d="$SRC/$1" sha=$2; shift 2
  git init -q "$d" && git -C "$d" remote add origin "$REPO" && git -C "$d" sparse-checkout set --no-cone "$@" \
    && for i in 1 2 3 4; do git -C "$d" fetch -q --depth 1 origin "$sha" && break; sleep $((i * 5)); done \
    && git -C "$d" checkout -q FETCH_HEAD && [ "$(git -C "$d" rev-parse HEAD)" = "$sha" ] \
    || { echo "FAILED: could not fetch $name at $sha"; exit 2; }
  echo "$name $sha ok"
}
fetch gpulab "$GPULAB_SHA" /experiments/gpulab/
fetch chesslab "$CHESSLAB_SHA" /experiments/chesslab/
fetch nvt "$NVT_SHA" /experiments/llmasm/kaggle/nvt.h '/experiments/llmasm/pascal/*.h'
fetch pokerlab "$POKERLAB_SHA" /poker-evolution-lab/
# the run uses the committed cubins; the Turing loader must accept them before any GPU time is spent
GPULAB=$SRC/gpulab/experiments/gpulab
echo "$GPULAB_SHA" > "$GPULAB/COMMIT"
OUT=$OUT GPULAB=$GPULAB CHESSLAB=$SRC/chesslab/experiments/chesslab NVT=$SRC/nvt/experiments/llmasm/kaggle \
  POKERLAB=$SRC/pokerlab/poker-evolution-lab bash "$GPULAB/kaggle/${RUN_SCRIPT:-run_t4.sh}"
rc=$?
{ echo; echo "## Provenance"; echo; sed 's/^/    /' PINS; nvidia-smi -L | sed 's/^/    /'; } >> "$OUT/REPORT.md"
echo "run_t4.sh exit $rc"; exit $rc
