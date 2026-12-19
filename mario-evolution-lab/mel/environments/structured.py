"""Structured observations read from game memory instead of pixels.

The grid follows SethBling's MarI/O for Super Mario World, the best-known
case of NEAT playing this game: a (2r+1) x (2r+1) grid of 16-pixel cells
centred on Mario, where a solid tile is +1, an enemy (active sprite) is -1
and anything else is 0. On top of the grid come four scalars: Mario's
horizontal and vertical speed, whether he is in the air, and his height in
the level.

Super Mario World RAM used (bank $7E/$7F, horizontal levels):
    $94/$96      Mario x / y in the level (16-bit)
    $7B / $7D    x / y speed (signed)
    $72          in-air flag (0 on the ground)
    $5B bit 0    vertical level (the tile layout below is for horizontal ones)
    $7EC800 / $7FC800  Map16 tile number, low / high byte; screen s, tile
                 (x, y) at index s*0x1B0 + y*16 + x. High byte 1 = the
                 solid-tile page, which is MarI/O's solidity test.
    $14C8 (+slot)  sprite status, 12 slots; $E4/$14E0 x, $D8/$14D4 y

These addresses were checked against the RAM in the six original save
states (`mel inspect-state --grid`); speeds and sprites still need the
emulator check that `mel doctor` prints.
"""

from __future__ import annotations

import numpy as np

CELL = 16
WRAM = 0x7E0000


class RamView:
    """Reads Super Mario World facts out of a 128 KB WRAM image ($7E0000-$7FFFFF)."""

    def __init__(self, wram: bytes):
        if len(wram) < 0x20000:
            raise ValueError(f"expected 128 KB of WRAM, got {len(wram)} bytes")
        self.ram = wram

    @classmethod
    def from_blocks(cls, blocks) -> "RamView":
        """From stable-retro's ``data.memory.blocks`` ({start address: bytes})."""
        for start, data in dict(blocks).items():
            if start <= WRAM and start + len(data) >= WRAM + 0x20000:
                off = WRAM - start
                return cls(bytes(data[off : off + 0x20000]))
        raise ValueError("no memory block covers WRAM $7E0000-$7FFFFF")

    def u8(self, a: int) -> int:
        return self.ram[a]

    def s8(self, a: int) -> int:
        v = self.ram[a]
        return v - 256 if v > 127 else v

    def u16(self, a: int) -> int:
        return self.ram[a] | (self.ram[a + 1] << 8)

    def s16(self, a: int) -> int:
        v = self.u16(a)
        return v - 65536 if v > 32767 else v

    # --- GameView interface ------------------------------------------------------
    @property
    def mario_x(self) -> int:
        return self.s16(0x94)

    @property
    def mario_y(self) -> int:
        return self.s16(0x96)

    @property
    def x_speed(self) -> int:
        return self.s8(0x7B)

    @property
    def y_speed(self) -> int:
        return self.s8(0x7D)

    @property
    def airborne(self) -> bool:
        return self.u8(0x72) != 0

    @property
    def vertical_level(self) -> bool:
        return bool(self.u8(0x5B) & 1)

    def tile(self, px: int, py: int) -> int:
        """Map16 tile number at level pixel (px, py); -1 outside the level."""
        x, y = px // CELL, py // CELL
        if x < 0 or not 0 <= y < 27:
            return -1
        idx = (x // 16) * 0x1B0 + y * 16 + x % 16
        if idx >= 0x3800:
            return -1
        return self.ram[0xC800 + idx] | (self.ram[0x1C800 + idx] << 8)

    def solid(self, px: int, py: int) -> bool:
        t = self.tile(px, py)
        return t >= 0 and (t >> 8) == 1

    def sprites(self) -> list[tuple[int, int]]:
        out = []
        for k in range(12):
            if self.ram[0x14C8 + k]:
                out.append((self.ram[0xE4 + k] | (self.ram[0x14E0 + k] << 8),
                            self.ram[0xD8 + k] | (self.ram[0x14D4 + k] << 8)))
        return out


class StructuredEncoder:
    """MarI/O-style tile/sprite grid plus 4 scalars."""

    def __init__(self, radius: int = 6):
        self.radius = radius
        self.side = 2 * radius + 1
        self.size = self.side * self.side + 4

    def grid(self, view) -> np.ndarray:
        r = self.radius
        g = np.zeros((self.side, self.side), dtype=np.float64)
        if getattr(view, "vertical_level", False):
            return g  # tile layout differs; reported as an empty grid for now
        mx, my = view.mario_x, view.mario_y
        sprites = view.sprites()
        for j, dy in enumerate(range(-r * CELL, (r + 1) * CELL, CELL)):
            for i, dx in enumerate(range(-r * CELL, (r + 1) * CELL, CELL)):
                if view.solid(mx + dx + 8, my + dy):
                    g[j, i] = 1.0
                for sx, sy in sprites:
                    if abs(sx - (mx + dx)) <= 8 and abs(sy - (my + dy)) <= 8:
                        g[j, i] = -1.0
        return g

    def encode(self, view) -> np.ndarray:
        scalars = np.array([
            view.x_speed / 64.0,
            view.y_speed / 64.0,
            1.0 if view.airborne else 0.0,
            view.mario_y / 432.0,
        ])
        return np.concatenate([self.grid(view).ravel(), scalars])

    def ascii(self, view) -> str:
        g = self.grid(view)
        rows = []
        for j in range(self.side):
            rows.append("".join("M" if (j == self.radius and i == self.radius) else
                                {1.0: "#", -1.0: "e", 0.0: "."}[g[j, i]] for i in range(self.side)))
        return "\n".join(rows)
