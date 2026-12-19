import numpy as np
import pytest

from compression import pcm


def test_pcm1_round_trip_exact_and_checksummed():
    rng = np.random.default_rng(0)
    w = {"mu": rng.normal(size=34).astype(np.float32), "W1": rng.normal(size=(34, 128)).astype(np.float32),
         "extra": np.arange(5, dtype=np.int8)}
    blob = pcm.pack(w, {"name": "t"})
    w2, h = pcm.unpack(blob)
    assert h["meta"]["name"] == "t"
    assert all(np.array_equal(w[k], w2[k]) and w[k].dtype == w2[k].dtype for k in w)
    assert all(e["offset"] % pcm.ALIGN == 0 for e in h["tensors"])
    bad = bytearray(blob)
    bad[-1] ^= 1
    with pytest.raises(ValueError):
        pcm.unpack(bytes(bad))
