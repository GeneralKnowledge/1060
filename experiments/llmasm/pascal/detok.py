#!/usr/bin/env python3
"""Turn Qwen token ids into text using the GGUF's own vocab (byte-level BPE)."""
import os, sys
for p in os.environ.get("GGUF_PY", "").split(":"):
    if p: sys.path.insert(0, p)
import gguf

def byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

r = gguf.GGUFReader(sys.argv[1])
f = r.fields["tokenizer.ggml.tokens"]
toks = [bytes(f.parts[i]).decode("utf-8") for i in f.data]
dec = byte_decoder()
ids = [int(x) for x in sys.argv[2].replace(" ", "").split(",") if x]
out = bytearray()
for i in ids:
    t = toks[i]
    if t.startswith("<|") and t.endswith("|>"):
        out += t.encode(); continue
    out += bytes(dec.get(ch, ord("?")) for ch in t)
sys.stdout.write(out.decode("utf-8", "replace") + "\n")
