#!/usr/bin/env bash
# Chess Evolution Lab E1 setup: Stockfish 18 + chesslab patch, the two official nets,
# fastchess and the UHO opening book, all pinned. Everything goes to $CHESSLAB_HOME
# (default ~/chesslab-work); nothing GPL-licensed is copied into this repository.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
W="${CHESSLAB_HOME:-$HOME/chesslab-work}"
ARCH="${SF_ARCH:-native}"
mkdir -p "$W" && cd "$W"
python3 -c "import numpy, chess" 2>/dev/null || pip install --quiet numpy chess

if [ ! -d sf18 ]; then
  git clone -q --depth 1 --branch sf_18 https://github.com/official-stockfish/Stockfish.git sf18
  git -C sf18 apply "$HERE/patches/sf18-chesslab.patch"
fi
if [ ! -f nets/nn-c288c895ea92.nnue ]; then
  mkdir -p npm && (cd npm && npm pack --silent stockfish@18.0.8 >/dev/null && tar xzf stockfish-18.0.8.tgz package/bin/stockfish-18-single.wasm)
  python3 "$HERE/e1/get_nets.py" npm/package/bin/stockfish-18-single.wasm nets
  rm -rf npm
fi
cp nets/*.nnue sf18/src/
[ -x sf18/src/stockfish ] || make -C sf18/src -j"$(nproc)" build ARCH="$ARCH" COMP=gcc >/dev/null
BENCH=$(CHESSLAB_NET= sf18/src/stockfish bench 2>&1 | awk '/Nodes searched/{print $4}')
[ "$BENCH" = 2050811 ] || { echo "bench $BENCH != 2050811 (release signature)"; exit 1; }
if [ ! -x fastchess/fastchess ]; then
  git clone -q https://github.com/Disservin/fastchess.git && git -C fastchess checkout -q 319f46bc3e311ea4d6aba1a9fe02d3d1fa932211
  make -C fastchess -j"$(nproc)" >/dev/null
fi
if [ ! -f book/UHO_Lichess_4852_v1.epd ]; then
  mkdir -p book && curl -sSL -o book/uho.zip https://github.com/official-stockfish/books/raw/master/UHO_Lichess_4852_v1.epd.zip
  (cd book && unzip -o -q uho.zip && rm uho.zip)
fi
echo "ready in $W (bench $BENCH)"
