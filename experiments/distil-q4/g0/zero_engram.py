#!/usr/bin/env python3
"""C1 (PLE removal) for llama.cpp: copy a Qwen4 GGUF shard with the n-gram table's bytes left as zeros.

Qwen4's PLE layer (transformers qwen4_moe, Qwen4MoeTextPLELayer) maps the hashed n-gram embeddings through
bias-free key/value projections; value = 0 makes the gated value 0, its RMS-normed copy 0 and the SiLU conv 0, so
the layer adds exactly 0 to the residual: zero embeddings == PLE removed.  Zero bytes are zero weights in every
GGUF block format used here (block scale d = 0).  The copy is sparse: the table becomes a hole and costs no disk.
Every other tensor in the shard is copied byte for byte (the script refuses if the shard holds tensors it cannot
name).  python3 zero_engram.py IN.gguf OUT.gguf [--pattern per_layer_token_embd]
"""
import argparse
import os
import sys

from gguf import GGUFReader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--pattern", default="per_layer_token_embd")
    a = ap.parse_args()
    r = GGUFReader(a.src)
    size = os.path.getsize(a.src)
    zero = [t for t in r.tensors if a.pattern in t.name]
    keep = [t for t in r.tensors if a.pattern not in t.name]
    if not zero:
        sys.exit(f"no tensor matching {a.pattern!r} in {a.src}: tensors {[t.name for t in r.tensors][:10]}")
    zb = sum(int(t.n_bytes) for t in zero)
    print(f"{len(zero)} tensors zeroed ({zb / 1e9:.2f} GB), {len(keep)} copied, header {r.data_offset} bytes")
    with open(a.src, "rb") as fi, open(a.dst + ".part", "wb") as fo:
        fo.write(fi.read(r.data_offset))      # header + tensor infos, unchanged
        fo.truncate(size)                     # the rest starts as a hole (reads as zeros)
        for t in keep:
            fi.seek(t.data_offset)
            fo.seek(t.data_offset)
            left = int(t.n_bytes)
            while left:
                b = fi.read(min(left, 1 << 24))
                fo.write(b)
                left -= len(b)
    os.replace(a.dst + ".part", a.dst)
    st = os.stat(a.dst)
    print(f"wrote {a.dst}: {st.st_size / 1e9:.2f} GB apparent, {st.st_blocks * 512 / 1e9:.3f} GB on disk")


if __name__ == "__main__":
    main()
