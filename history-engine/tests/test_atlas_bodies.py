"""Body-sheet packer (atlas_client/tools/pack_bodies.py): the palette width it writes covers every colour slot it
assigns, so the client can size its palette from the pack, and a bake with more fixed colours than a byte can
hold is refused instead of being packed wrong."""
import importlib.util
import json
import os

import numpy as np
import pytest
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "pack_bodies", os.path.join(HERE, "..", "atlas_client", "tools", "pack_bodies.py"))
pack_bodies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack_bodies)

SLOTS = ["skin", "hair", "hat", "beard", "shirt", "sleeve", "legs", "shoes", "tunic", "dress", "apron", "belt", "trim"]


def _bake(root, n_fixed):
    """One body, 8 facings, 1 frame: a column of key-coloured texels plus n_fixed distinct non-key colours."""
    keys = {s: "#%02x%02x%02x" % (40 + 15 * i, 200 - 10 * i, 90) for i, s in enumerate(SLOTS)}
    json.dump({"slots": SLOTS, "keys": keys, "pitch_deg": 41.5, "frames": {"idle": 1}, "bodies": ["b"]},
              open(os.path.join(root, "bodies.json"), "w"))
    d = os.path.join(root, "raw", "41", "b")
    os.makedirs(d)
    h, w = 64, 32
    idm = np.zeros((h, w, 4), np.uint8)
    for i, s in enumerate(SLOTS):
        idm[2 + i, 16] = [int(keys[s][j:j + 2], 16) for j in (1, 3, 5)] + [255]
    for c in range(n_fixed):                     # bright reds, far from every key's chromaticity
        y, x = 20 + c // 8, 12 + c % 8
        idm[y, x] = [250, 250 - c % 200, 30 + (c // 200) * 100, 255]
    for f in pack_bodies.FACINGS:
        Image.fromarray(idm, "RGBA").save(os.path.join(d, "id_idle_%s_00.png" % f))
        Image.fromarray(idm, "RGBA").save(os.path.join(d, "idle_%s_00.png" % f))


def test_palette_width_covers_every_slot(tmp_path):
    _bake(str(tmp_path), 60)                     # 14 + 60 slots: more than the old fixed 64
    out = tmp_path / "out"
    pack_bodies.main(str(tmp_path), str(out))
    info = json.load(open(out / "bodies.json"))
    top = max(int(k) for k in info["fixed"])
    assert top >= 64
    assert info["palette_width"] > top
    slots = np.array(Image.open(out / "atlas.png"))[..., 1]
    assert slots.max() == top and slots.max() < info["palette_width"]


def test_too_many_fixed_colours_refused(tmp_path):
    _bake(str(tmp_path), 260)                    # 14 + 260 > 256: cannot be stored in one byte
    with pytest.raises(SystemExit, match="fixed colours"):
        pack_bodies.main(str(tmp_path), str(tmp_path / "out"))
