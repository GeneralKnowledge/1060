"""Deployment tier (NQD1): row encodings and the decode rule must reproduce
QTensor.dequant() + np.round exactly."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import deploy, mixed, quant  # noqa: E402

RANGES = {"i16": (-32768, 32767), "i8": (-127, 127), "i4": (-7, 7), "t2": (-1, 1)}


@pytest.mark.parametrize("fmt", list(RANGES))
@pytest.mark.parametrize("cols", [1, 3, 8, 127, 128])
def test_rows_roundtrip(fmt, cols):
    lo, hi = RANGES[fmt]
    c = np.random.default_rng(cols).integers(lo, hi + 1, size=(37, cols))
    rows = deploy.encode_rows(c, fmt)
    assert rows.shape[1] % 16 == 0
    assert np.array_equal(deploy.decode_rows(rows, fmt, cols), c)


def test_nibble_and_trit_order():
    r = deploy.encode_rows(np.array([[-7, 7, 0, 1]]), "i4")
    assert r[0, 0] == (1 | (15 << 4)) and r[0, 1] == (8 | (9 << 4))
    r = deploy.encode_rows(np.array([[-1, 0, 1, 1]]), "t2")
    assert r[0, 0] == (0 | (1 << 2) | (2 << 4) | (2 << 6))


@pytest.mark.parametrize("scheme", ["int8", "int4", "ternary"])
@pytest.mark.parametrize("axis", [0, 1])
def test_table_matches_dequant(scheme, axis):
    rng = np.random.default_rng(7)
    w = (rng.standard_t(3, size=(256, 128)) * 40).astype(np.float32)
    qt = quant.quantize(w, scheme, axis, 64)
    ref = np.clip(np.round(qt.dequant()), -32768, 32767).astype(np.int16)
    tab = deploy.build_table([(np.arange(256), qt)], 256)
    blob = deploy.write({"t": tab}, {"x": np.arange(5, dtype=np.int32)}, {"model": "test"})
    man, tabs, raw = deploy.read(blob)
    assert np.array_equal(deploy.dequant_table(tabs["t"]), ref)
    assert np.array_equal(raw["x"], np.arange(5))
    assert man["format"] == "NQD1"


def test_tiered_table():
    rng = np.random.default_rng(3)
    w = rng.integers(-900, 900, size=(300, 128)).astype(np.int16)
    tiers = [(0.5, "int8"), (0.3, "int4"), (0.2, "ternary")]
    tier = mixed.assign_tiers(rng.exponential(size=300), tiers)
    deq, parts = mixed.quantize_rows(w, tier, tiers, group=64)
    ref = np.clip(np.round(deq), -32768, 32767).astype(np.int16)
    tab = deploy.build_table([(rows, q) for _, _, q, rows in parts], 300)
    _, tabs, _ = deploy.read(deploy.write({"ft": tab}, {}, {}))
    assert np.array_equal(deploy.dequant_table(tabs["ft"]), ref)
