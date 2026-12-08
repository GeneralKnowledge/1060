#!/usr/bin/env python3
"""Offline checks: torch-free .bin loader, lossless round trips, structure probe, ladder end to end.

  python3 test_ladder.py
"""
import io
import os
import pickle
import subprocess
import sys
import tempfile
import types
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import formats  # noqa: E402
import structure  # noqa: E402
import tsmodel as tm  # noqa: E402


def fake_torch_bin(path, tensors):
    """Write a torch-style zip checkpoint without torch, via stand-in classes."""
    torch = types.ModuleType("torch")
    utils = types.ModuleType("torch._utils")

    class FloatStorage:
        pass
    FloatStorage.__module__ = "torch"
    FloatStorage.__qualname__ = "FloatStorage"
    torch.FloatStorage = FloatStorage

    def _rebuild_tensor_v2(*a):
        raise AssertionError
    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"
    utils._rebuild_tensor_v2 = _rebuild_tensor_v2
    sys.modules["torch"], sys.modules["torch._utils"] = torch, utils

    class T:
        def __init__(self, key, shape):
            self.key, self.shape = key, shape

        def __reduce__(self):
            stride = tuple(int(np.prod(self.shape[i + 1:])) for i in range(len(self.shape)))
            return (_rebuild_tensor_v2, (_Pid(self.key, int(np.prod(self.shape))), 0, self.shape, stride, False, {}))

    class _Pid:
        def __init__(self, key, n):
            self.key, self.n = key, n

    class P(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, _Pid):
                return ("storage", FloatStorage, obj.key, "cpu", obj.n)
            return None
    buf = io.BytesIO()
    P(buf, protocol=2).dump({k: T(str(i), v.shape) for i, (k, v) in enumerate(tensors.items())})
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("archive/data.pkl", buf.getvalue())
        for i, v in enumerate(tensors.values()):
            z.writestr(f"archive/data/{i}", v.astype(np.float32).tobytes())
    del sys.modules["torch"], sys.modules["torch._utils"]


def test_torch_bin():
    rng = np.random.default_rng(1)
    t = {"a.weight": rng.standard_normal((5, 7)).astype(np.float32), "b": rng.standard_normal(3).astype(np.float32)}
    with tempfile.TemporaryDirectory() as d:
        fake_torch_bin(os.path.join(d, "pytorch_model.bin"), t)
        got = tm.load_state(d)
    for k in t:
        assert np.array_equal(got[k], t[k]), k
    print("torch-free .bin loader: ok")


def test_lossless():
    rng = np.random.default_rng(2)
    w = (rng.standard_normal((96, 64)) * 0.05).astype(np.float32)
    r = formats.lossless_tensor(w)
    assert r["coded_shuffled_bits"] < 32
    rows = formats.lowrank_predictor_bits(w, [4, 16])
    assert rows[0]["rank"] == 0 and len(rows) == 3
    o = formats.ordered_int(w)
    assert np.array_equal(formats.from_ordered_int(o.reshape(-1)), w.reshape(-1))
    assert np.all(np.diff(formats.ordered_int(np.sort(w.ravel()))) >= 0)
    print("lossless round trips: ok")


def test_formats_bits():
    rng = np.random.default_rng(3)
    w = rng.standard_normal((256, 384)).astype(np.float32)
    assert formats.fmt_ternary(w).bits / w.size == 1.75
    assert abs(formats.fmt_q4(w).bits / w.size - 4.5) < 1e-9
    lb = formats.fmt_littlebit(w, 0.7, fit_steps=0)
    x = rng.standard_normal((3, 384)).astype(np.float32)
    assert np.allclose(lb.apply(x), x @ lb.dense().T, atol=1e-3)  # factorised == expanded
    print("format bit budgets + factorised execution: ok")


def test_structure():
    rng = np.random.default_rng(4)
    w = (rng.standard_normal((64, 8)) @ rng.standard_normal((8, 96))).astype(np.float32)
    r = structure.probe("lr8", w, rng)
    assert r["real"]["lowrank"][2]["captured"] > 0.999 and r["shuffled"]["lowrank"][2]["captured"] < 0.9
    a, b = rng.standard_normal((8, 12)), rng.standard_normal((8, 8))
    k = np.kron(a, b).astype(np.float32)
    assert structure.kron_curve(k, [0.05])[0]["captured"] > 0.999
    t = structure.toeplitz_proj(rng.standard_normal((32, 48)))
    assert abs(structure.energy(structure.toeplitz_proj(t), t) - 1) < 1e-9
    print("structure probe finds planted structure: ok")


def test_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([sys.executable, os.path.join(HERE, "make_synthetic.py"), d + "/m"], check=True)
        subprocess.run([sys.executable, os.path.join(HERE, "ladder.py"), "all", "--model", d + "/m",
                        "--out", d + "/r", "--chunks", "1", "--seq", "32", "--prompts", "2",
                        "--fit-steps", "2", "--formats", "fp16", "ternary", "lb0.55"],
                       check=True, stdout=subprocess.DEVNULL)
        rep = open(d + "/r/REPORT.md").read()
        assert "Lossy ladder" in rep and "gauge" in rep
        # fp16 of a random model must be near-identical
        import json
        rows = [json.loads(x) for x in open(d + "/r/lossy.jsonl")]
        fp16 = [r for r in rows if r["format"] == "fp16" and r["parts"] == "all"][0]
        assert fp16["top1_agree"] > 0.95, fp16
        assert fp16["kl"] < 1e-3, fp16  # catches dropped biases
        g = json.load(open(d + "/r/lossless.json"))["gauge"]
        assert g["reload_bit_exact"] and g["reload_logits_bit_exact"], g
    print("ladder end to end: ok")


if __name__ == "__main__":
    test_torch_bin()
    test_lossless()
    test_formats_bits()
    test_structure()
    test_end_to_end()
