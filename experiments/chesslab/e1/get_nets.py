"""Recover the two official Stockfish 18 nets from the stockfish@18.0.8 npm package.

The usual download host (tests.stockfishchess.org) is not reachable from every
environment; the npm package embeds both nets in its wasm build. Each recovered
net is checked against its name (nn-<first 12 hex of SHA-256>.nnue).
python3 e1/get_nets.py stockfish-18-single.wasm OUT_DIR
"""

import hashlib
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import sf18, wasm  # noqa: E402

WANT = {"nn-c288c895ea92.nnue", "nn-37f18f62d772.nnue"}

mem = wasm.linear_memory(open(sys.argv[1], "rb").read())
os.makedirs(sys.argv[2], exist_ok=True)
got = set()
for name, data in sf18.extract(mem):
    assert name == "nn-" + hashlib.sha256(data).hexdigest()[:12] + ".nnue"
    open(os.path.join(sys.argv[2], name), "wb").write(data)
    got.add(name)
    print(name, len(data))
missing = WANT - got
if missing:
    sys.exit(f"missing nets: {missing}")
