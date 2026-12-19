#!/usr/bin/env python3
# protocol emulator of vision/mmproj_embed for serve.py tests: the image "file" is text "WxH value", the grid is
# W x H, every row is FAKE_D floats equal to value; markers are the tokenizer's vision start / end ids
import os, struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import serve
tok = serve.Tokenizer(serve.gguf_meta(sys.argv[1])); FD = int(os.environ.get("FAKE_D") or 8)
vs, ve = tok.special["<|vision_start|>"], tok.special["<|vision_end|>"]
print("READY n_embd=%d gpu=0 mrope=1" % FD, flush=True)
for l in sys.stdin:
    f = l.split()
    if not f or f[0] == "QUIT": break
    try:
        g, v = open(f[1]).read().split()
        nx, ny = (int(x) for x in g.split("x")); v = float(v)
    except Exception as e:   # noqa: BLE001
        print("ERR cannot decode image %s" % f[1], flush=True); continue
    with open(f[2], "wb") as o: o.write(struct.pack("<f", v) * (nx * ny * FD))
    print("OK %d %d %d %d 1.0 %d %d" % (nx * ny, nx, ny, max(nx, ny), vs, ve), flush=True)
