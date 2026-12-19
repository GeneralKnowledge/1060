"""Observation contracts.

Each encoder turns an emulator frame (H x W x 3, uint8, RGB) into a flat
float vector of a fixed, declared size.

``legacy_pixels`` reproduces marioworld.py exactly:

    inx, iny = H // 6, W // 6            # 224x256 -> 37, 42
    img = cv2.cvtColor(rgb, COLOR_BGR2RGB)
    img = cv2.resize(img, (inx, iny))    # cv2 takes (width, height): 37 wide, 42 high
    gray = cv2.cvtColor(img, COLOR_RGB2GRAY)
    flat = gray.flatten()                # 1554 values in 0..255

The channel swap before RGB2GRAY means the grey value weights blue as if it
were red. It is kept here on purpose, because the legacy checkpoints were
evolved on it. Note also the swapped resize arguments: the image is squeezed
to 37 columns by 42 rows, not 42x37 as the original comments suggest.

``modern_pixels`` keeps the same 37x42 grid (so the NEAT input count, 1554,
and therefore the algorithm, are unchanged) but uses the correct RGB to grey
conversion and scales values to [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

ENCODERS = ("legacy_pixels", "modern_pixels")
OBSERVATIONS = ENCODERS + ("structured", "hybrid")


class ObservationContractError(ValueError):
    pass


@dataclass(frozen=True)
class PixelEncoder:
    mode: str = "modern_pixels"
    frame_shape: tuple[int, int, int] = (224, 256, 3)
    downscale: int = 6

    def __post_init__(self) -> None:
        if self.mode not in ENCODERS:
            raise ValueError(f"unknown observation encoder {self.mode!r}; expected one of {ENCODERS}")

    @property
    def grid(self) -> tuple[int, int]:
        """(width, height) passed to cv2.resize, in legacy argument order."""
        h, w, _ = self.frame_shape
        return h // self.downscale, w // self.downscale

    @property
    def size(self) -> int:
        a, b = self.grid
        return a * b

    def encode(self, frame: np.ndarray) -> np.ndarray:
        if frame.dtype != np.uint8 or tuple(frame.shape) != tuple(self.frame_shape):
            raise ObservationContractError(
                f"expected frame {self.frame_shape} uint8, got {frame.shape} {frame.dtype}"
            )
        if self.mode == "legacy_pixels":
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, self.grid)
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            return gray.flatten().astype(np.float64)
        img = cv2.resize(frame, self.grid, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        return gray.flatten().astype(np.float64) / 255.0


class ObservationEncoder:
    """Picks the observation mode for an environment.

    legacy_pixels / modern_pixels  the image only (see PixelEncoder)
    structured                     the tile/sprite grid + scalars (structured.py)
    hybrid                         modern pixels at ``downscale`` + structured
    """

    def __init__(self, mode: str = "modern_pixels", downscale: int = 6, radius: int = 6):
        from .structured import StructuredEncoder

        if mode not in OBSERVATIONS:
            raise ValueError(f"unknown observation {mode!r}; expected one of {OBSERVATIONS}")
        self.mode = mode
        self.pixels = None
        self.structured = None
        if mode in ENCODERS:
            self.pixels = PixelEncoder(mode, downscale=downscale)
        elif mode == "hybrid":
            self.pixels = PixelEncoder("modern_pixels", downscale=downscale)
        if mode in ("structured", "hybrid"):
            self.structured = StructuredEncoder(radius)
        self.size = (self.pixels.size if self.pixels else 0) + (self.structured.size if self.structured else 0)

    @property
    def needs_view(self) -> bool:
        return self.structured is not None

    def encode(self, frame, view=None) -> np.ndarray:
        parts = []
        if self.pixels is not None:
            parts.append(self.pixels.encode(frame))
        if self.structured is not None:
            parts.append(self.structured.encode(view))
        return parts[0] if len(parts) == 1 else np.concatenate(parts)
