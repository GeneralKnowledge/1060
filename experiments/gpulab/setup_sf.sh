#!/usr/bin/env bash
# Build Stockfish 18 with the gpulab eval probe (patches/sf18-evalprobe.patch) into $GPULAB_HOME/sf18.
# Nets: pass the directory holding nn-c288c895ea92.nnue + nn-37f18f62d772.nnue as $1, or let this
# script recover them from npm stockfish@18.0.8 with the chess lab's e1/get_nets.py ($CHESSLAB).
# No Stockfish source or net is committed; the patch itself is GPL-3.0-or-later (see LICENSING.md).
# Checks the release bench signature 2050811.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${GPULAB_HOME:-$HOME/gpulab-work}"
ARCH="${SF_ARCH:-native}"
mkdir -p "$W" && cd "$W"
NETS="${1:-$W/nets}"
if [ ! -f "$NETS/nn-37f18f62d772.nnue" ]; then
  : "${CHESSLAB:?set CHESSLAB to the chess lab's chesslab directory (for e1/get_nets.py) or pass a nets dir}"
  mkdir -p npm && (cd npm && npm pack --silent stockfish@18.0.8 >/dev/null && tar xzf stockfish-18.0.8.tgz package/bin/stockfish-18-single.wasm)
  python3 "$CHESSLAB/e1/get_nets.py" npm/package/bin/stockfish-18-single.wasm "$NETS" && rm -rf npm
fi
if [ ! -d sf18 ]; then
  git clone -q --depth 1 --branch sf_18 https://github.com/official-stockfish/Stockfish.git sf18
  git -C sf18 apply "$HERE/patches/sf18-evalprobe.patch"
fi
cp "$NETS"/nn-*.nnue sf18/src/
[ -x sf18/src/stockfish ] || make -C sf18/src -j"$(nproc)" build ARCH="$ARCH" COMP=gcc >/dev/null
BENCH=$(sf18/src/stockfish bench 2>&1 | awk '/Nodes searched/{print $4}')
[ "$BENCH" = 2050811 ] || { echo "bench $BENCH != 2050811 (release signature)"; exit 1; }
echo "SF=$W/sf18/src/stockfish NET=$NETS/nn-37f18f62d772.nnue (bench $BENCH)"
