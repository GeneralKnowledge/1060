"""Pack -> unpack -> Stockfish weights must reproduce the tested net exactly.

Run: python3 -m pytest experiments/chesslab/tests -q   (needs CHESSLAB_SMALL_NET for the
real-net test; the synthetic tests always run)."""

import hashlib
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nnuec import mixed, pack, quant, sf18  # noqa: E402
from e1 import variants  # noqa: E402

SCHEMES = ["int8", "int6", "int5", "int4", "int3", "int2", "mr2", "mr3", "ternary", "binary"]


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("axis,group", [(0, 0), (0, 64), (1, 32), (0, 48)])
def test_codes_roundtrip(scheme, axis, group):
    rng = np.random.default_rng(0)
    w = (rng.standard_t(3, size=(200, 64)) * 20).astype(np.float32)
    qt = quant.quantize(w, scheme, axis, group)
    back = pack.unpack(pack.pack({"w": qt}))["w"]
    assert np.array_equal(back.codes, qt.codes)
    assert np.array_equal(back.scales, qt.scales)
    assert np.array_equal(back.dequant(), qt.dequant())


def test_tiered_roundtrip():
    rng = np.random.default_rng(1)
    w = rng.integers(-300, 300, size=(500, 64)).astype(np.int16)
    imp = rng.exponential(size=500) * (rng.random(500) > 0.3)
    tiers = [(0.6, "int8"), (0.3, "int4"), (0.09, "ternary"), (0.01, "zero")]
    tier = mixed.assign_tiers(imp, tiers)
    deq, parts = mixed.quantize_rows(w, tier, tiers, group=32)
    entries = {"m.tier": tier.astype(np.uint8)}
    for t, _, q, _ in parts:
        if q is not None:
            entries[f"m.t{t}"] = q
    got = pack.materialise(pack.unpack(pack.pack(entries)))["m"]
    assert np.array_equal(got, deq)


NET = os.environ.get("CHESSLAB_SMALL_NET")


@pytest.mark.skipif(not NET, reason="set CHESSLAB_SMALL_NET to the SF18 small net")
@pytest.mark.parametrize("v", [k for k in variants.VARIANTS if k not in ("U1", "U2")] + ["U1", "U2"])
def test_sf18_variant_roundtrip(v):
    base = sf18.load(NET)
    usage = np.random.default_rng(2).exponential(size=sf18.PSQ_DIMS)
    net, stats = variants.build(base, variants.VARIANTS[v], {"ft.psq": usage})
    blob = pack.pack(stats["_entries"])
    rebuilt = variants.from_container(base, blob)
    a, b = sf18.serialize(rebuilt), sf18.serialize(net)
    assert hashlib.sha256(a).digest() == hashlib.sha256(b).digest()
