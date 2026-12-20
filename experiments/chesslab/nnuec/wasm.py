"""Rebuild a WebAssembly module's initial linear memory from its data segments.

Emscripten splits large embedded blobs (such as an NNUE net) into many data
segments and drops long zero runs, so the blob is only contiguous after the
segments are laid out at their memory offsets.
"""

from __future__ import annotations


def _uleb(d: bytes, o: int) -> tuple[int, int]:
    r = s = 0
    while True:
        b = d[o]; o += 1
        r |= (b & 0x7F) << s; s += 7
        if b < 0x80:
            return r, o


def _sleb(d: bytes, o: int) -> tuple[int, int]:
    r = s = 0
    while True:
        b = d[o]; o += 1
        r |= (b & 0x7F) << s; s += 7
        if b < 0x80:
            return (r - (1 << s) if b & 0x40 else r), o


def linear_memory(wasm: bytes) -> bytes:
    if wasm[:4] != b"\0asm":
        raise ValueError("not a wasm module")
    o, mem = 8, bytearray()
    while o < len(wasm):
        sid = wasm[o]; o += 1
        size, o = _uleb(wasm, o)
        end = o + size
        if sid == 11:                                  # data section
            n, o = _uleb(wasm, o)
            for _ in range(n):
                flags, o = _uleb(wasm, o)
                if flags == 1:                         # passive segment: skip
                    ln, o = _uleb(wasm, o)
                    o += ln
                    continue
                if flags == 2:
                    _, o = _uleb(wasm, o)
                if wasm[o] != 0x41:
                    raise ValueError("unsupported segment offset expression")
                off, o = _sleb(wasm, o + 1)
                o += 1                                 # 0x0b end
                ln, o = _uleb(wasm, o)
                if len(mem) < off + ln:
                    mem.extend(b"\0" * (off + ln - len(mem)))
                mem[off:off + ln] = wasm[o:o + ln]
                o += ln
        o = end
    return bytes(mem)
