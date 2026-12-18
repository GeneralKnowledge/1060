"""A small deterministic side-scroller that stands in for the emulator.

It exists so the whole lab (environment contract, NEAT training, evaluation,
checkpoints, reproducibility) can be tested on machines without the Super
Mario World ROM. It is not a Mario clone and results on it say nothing about
Super Mario World.

It speaks the same raw interface as the retro emulator: 224x256x3 uint8
frames, a 12-button mask in SNES order, and the same RAM-style info keys
(x, y, lives, score, coins, player_animation, end_level_timer, game_mode).
A layout is generated from ``level_seed``, so several levels exist for
generalisation tests.
"""

from __future__ import annotations

import numpy as np

from .actions import BUTTON_INDEX

H, W = 224, 256
GROUND_Y = 192  # screen row of the ground surface
TILE = 16
DEATH_ANIMATION = 9


class SyntheticGame:
    """Raw emulator stand-in. ``step(mask)`` advances one frame."""

    buttons = ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")

    def __init__(self, level_seed: int = 0, length: int = 1600, lives: int = 4):
        self.level_seed = level_seed
        self.length = length
        self.start_lives = lives
        rng = np.random.RandomState(level_seed)
        # Gaps (pits) and walls (pipes) placed after a safe start zone.
        self.gaps: list[tuple[int, int]] = []
        self.walls: list[tuple[int, int, int]] = []  # (x0, x1, height)
        x = 160
        while x < length - 160:
            x += int(rng.randint(90, 200))
            if rng.rand() < 0.5:
                width = int(rng.randint(24, 48))
                self.gaps.append((x, x + width))
                x += width
            else:
                self.walls.append((x, x + 24, int(rng.choice([16, 24, 32]))))
                x += 24
        self.coins = [int(c) for c in rng.randint(100, length - 100, size=6)]
        self.reset()

    # -- state -------------------------------------------------------------
    def reset(self) -> None:
        self.px, self.py = 16.0, 0.0  # py = height above ground (>= 0 on ground)
        self.vx, self.vy = 0.0, 0.0
        self.on_ground = True
        self.jump_held = False
        self.falling = False  # dropped below ground level in a pit: no way out
        self.lives = self.start_lives
        self.score = 0
        self.coin_count = 0
        self.taken: set[int] = set()
        self.dead_timer = 0
        self.end_timer = 0
        self.frame_count = 0

    def _in_gap(self, x: float) -> bool:
        return any(a <= x < b for a, b in self.gaps)

    def _wall_height(self, x: float) -> int:
        for a, b, h in self.walls:
            if a <= x < b:
                return h
        return 0

    def step(self, mask) -> None:
        self.frame_count += 1
        if self.end_timer:
            self.end_timer = min(self.end_timer + 1, 255)
            return
        if self.dead_timer:
            self.dead_timer += 1
            if self.dead_timer > 30:  # respawn after a short death animation
                self.lives -= 1
                lives = self.lives
                score, coins, taken = self.score, self.coin_count, self.taken
                self.reset()
                self.lives, self.score, self.coin_count, self.taken = lives, score, coins, taken
            return
        right = mask[BUTTON_INDEX["RIGHT"]]
        left = mask[BUTTON_INDEX["LEFT"]]
        run = mask[BUTTON_INDEX["Y"]] or mask[BUTTON_INDEX["X"]]
        jump = mask[BUTTON_INDEX["B"]] or mask[BUTTON_INDEX["A"]]
        top = 3.0 if run else 2.0
        target = top * (int(right) - int(left))
        self.vx += float(np.clip(target - self.vx, -0.25, 0.25))
        if jump and self.on_ground and not self.jump_held:
            self.vy = 6.0
            self.on_ground = False
        self.jump_held = bool(jump)
        if not jump and self.vy > 2.0:
            self.vy = 2.0  # short hop when the button is released early
        if self.falling:
            self.vx = 0.0
        nx = min(max(self.px + self.vx, 0.0), float(self.length))
        wall = self._wall_height(nx)
        if wall and self.py < wall:
            nx = self.px  # blocked by the wall
            self.vx = 0.0
        self.px = nx
        self.vy -= 0.35
        self.py += self.vy
        floor = self._wall_height(self.px)
        if self._in_gap(self.px) and floor == 0:
            if self.py < -2:
                self.falling = True
                self.on_ground = False
            if self.py < -24:
                self.dead_timer = 1
                return
        elif self.py <= floor:
            self.py, self.vy, self.on_ground = float(floor), 0.0, True
        else:
            self.on_ground = False
        for c in self.coins:
            if c not in self.taken and abs(self.px - c) < 8 and self.py > 10:
                self.taken.add(c)
                self.coin_count += 1
                self.score += 20
        if self.px >= self.length - 16:
            self.end_timer = 1
            self.score += 500

    # -- emulator-like accessors ---------------------------------------------
    def info(self) -> dict:
        return {
            "x": int(self.px),
            "y": int(max(0.0, 400 - self.py)),
            "lives": int(self.lives),
            "score": int(self.score // 10),  # SMW stores score / 10
            "coins": int(self.coin_count),
            "player_animation": DEATH_ANIMATION if self.dead_timer else 0,
            "end_level_timer": int(self.end_timer),
            "game_mode": 20,
            "powerup": 0,
            "translevel": int(self.level_seed) & 0xFF,
        }

    def screen(self) -> np.ndarray:
        img = np.zeros((H, W, 3), dtype=np.uint8)
        img[:, :] = (92, 148, 252)  # sky
        cam = int(self.px) - 64
        cols = np.arange(W) + cam
        ground = np.ones(W, dtype=bool)
        for a, b in self.gaps:
            ground &= ~((cols >= a) & (cols < b))
        ground &= (cols >= 0) & (cols <= self.length)
        img[GROUND_Y:, ground] = (200, 76, 12)
        for a, b, h in self.walls:
            m = (cols >= a) & (cols < b)
            img[GROUND_Y - h : GROUND_Y, m] = (0, 168, 0)
        for c in self.coins:
            if c in self.taken:
                continue
            sx = c - cam
            if 0 <= sx < W - 4:
                img[GROUND_Y - 24 : GROUND_Y - 18, sx : sx + 4] = (252, 216, 0)
        flag = self.length - cam
        if 0 <= flag < W - 2:
            img[GROUND_Y - 80 : GROUND_Y, flag : flag + 2] = (255, 255, 255)
        my = int(GROUND_Y - self.py)
        y0, y1 = max(0, my - 16), min(H, max(0, my))
        img[y0:y1, 60:68] = (228, 0, 88)
        return img


class SyntheticView:
    """The synthetic game seen through the same interface as RamView, in
    Super Mario World-like level coordinates (ground surface at y = 384,
    Mario's top at y = 352 when standing)."""

    GROUND = 384
    vertical_level = False

    def __init__(self, game: SyntheticGame):
        self.g = game

    @property
    def mario_x(self) -> int:
        return int(self.g.px)

    @property
    def mario_y(self) -> int:
        return int(352 - self.g.py)

    @property
    def x_speed(self) -> int:
        return int(round(self.g.vx * 16))

    @property
    def y_speed(self) -> int:
        return int(round(-self.g.vy * 8))

    @property
    def airborne(self) -> bool:
        return not self.g.on_ground

    def solid(self, px: int, py: int) -> bool:
        if px < 0:
            return True
        for a, b, h in self.g.walls:
            if a <= px < b and py >= self.GROUND - h:
                return True
        return py >= self.GROUND and px <= self.g.length and not self.g._in_gap(px)

    def sprites(self) -> list:
        return []
