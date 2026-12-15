#!/usr/bin/env python3
"""Synthetic test images (24-bit BMP, stdlib only) for run_vision.sh: a red square on blue, three green circles
on white, vertical black/white stripes. Answers: red on blue, 3, vertical."""
import struct
import sys


def bmp(path, w, h, px):
    row = (w * 3 + 3) & ~3
    data = bytearray()
    for y in range(h - 1, -1, -1):   # bottom-up
        r = bytearray()
        for x in range(w):
            R, G, B = px(x, y)
            r += bytes((B, G, R))
        data += r + b"\0" * (row - w * 3)
    hdr = struct.pack("<2sIHHI", b"BM", 54 + len(data), 0, 0, 54) + struct.pack("<IiiHHIIiiII", 40, w, h, 1, 24, 0, len(data), 2835, 2835, 0, 0)
    open(path, "wb").write(hdr + data)


d = sys.argv[1]
bmp(f"{d}/red_square.bmp", 384, 384, lambda x, y: (220, 30, 30) if 112 <= x < 272 and 112 <= y < 272 else (30, 60, 200))
C = [(90, 100), (290, 130), (190, 280)]
bmp(f"{d}/circles.bmp", 384, 384, lambda x, y: (20, 170, 40) if any((x - a) ** 2 + (y - b) ** 2 < 50 ** 2 for a, b in C) else (255, 255, 255))
bmp(f"{d}/stripes.bmp", 384, 384, lambda x, y: (0, 0, 0) if (x // 48) % 2 else (255, 255, 255))
print("wrote red_square.bmp circles.bmp stripes.bmp to", d)
