"""Painting process checks on a synthetic picture (no photos needed). Run: python3 tests/test_process.py

1. replaying the saved ops.json gives the identical painting (byte for byte)
2. the same settings give the same operations (determinism)
3. every palette operation uses a palette colour; phases never go backwards
4. lower complexity -> fewer operations
"""
import json
import os
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from dreamforge import studio  # noqa: E402
from dreamforge.process import operations as opsmod  # noqa: E402


def picture():
    h, w = 240, 320
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = np.linspace(255, 170, h)[:, None, None] * np.array([1.0, 0.85, 0.6])   # sky gradient (BGR)
    cv2.rectangle(img, (0, 170), (w, h), (60, 120, 70), -1)                               # field
    cv2.circle(img, (210, 120), 45, (80, 90, 200), -1)                                    # red ball
    for i in range(12):
        cv2.circle(img, (20 + 25 * i, 200 + (i % 3) * 8), 3, (230, 240, 250), -1)       # small flowers
    return img


def main():
    tmp = tempfile.mkdtemp()
    src = os.path.join(tmp, "src.png")
    cv2.imwrite(src, picture())
    before = open(src, "rb").read()
    a = studio.run(src, os.path.join(tmp, "a"), colours=8, complexity=0.8)
    b = studio.run(src, os.path.join(tmp, "b"), colours=8, complexity=0.8)
    s = studio.run(src, os.path.join(tmp, "s"), colours=5, complexity=0.2)
    doc = json.load(open(os.path.join(tmp, "a", "ops.json")))
    img, _, _ = opsmod.replay(doc["ops"], doc["width"], doc["height"])
    painted = cv2.imread(os.path.join(tmp, "a", "painting.png"))
    assert np.array_equal(img, painted), "replay of ops.json differs from painting.png"
    assert a["replay_identical"] and s["replay_identical"]
    assert open(os.path.join(tmp, "a", "ops.json")).read() == open(os.path.join(tmp, "b", "ops.json")).read(), "not deterministic"
    pal = json.load(open(os.path.join(tmp, "a", "palette.json")))["colours"]
    hexes = {c["rgb"] for c in pal}
    phases = [o["phase"] for o in doc["ops"]]
    assert phases == sorted(phases), "phases go backwards"
    assert all(o["hex"] in hexes for o in doc["ops"] if "hex" in o), "colour outside the palette"
    assert s["operations"] < a["operations"], "simple painting should need fewer operations"
    assert open(src, "rb").read() == before, "source changed"
    print("PASS", {"detailed_ops": a["operations"], "simple_ops": s["operations"], "skill": [a["skill"], s["skill"]]})


if __name__ == "__main__":
    main()
