"""The three container guarantees on toy formats (real readers arrive in Stage 4)."""

import io
import json
import struct

import numpy as np
import pytest

from compression_core.container import Decoded, check_writer, differences, read_any


class OldFormat:
    """Stands in for a legacy container: npz payload."""
    name = "old"

    def sniff(self, b):
        return b[:2] == b"PK"

    def read(self, b):
        z = np.load(io.BytesIO(b))
        meta = json.loads(bytes(z["__meta__"]).decode())
        return Decoded({k: z[k] for k in z.files if k != "__meta__"}, meta, self.name)

    @staticmethod
    def write(t, meta):
        buf = io.BytesIO()
        np.savez(buf, __meta__=np.frombuffer(json.dumps(meta).encode(), np.uint8), **t)
        return buf.getvalue()


class NewFormat:
    """Stands in for the unified container: magic, JSON header, 64-byte aligned payload."""
    name = "new"

    def sniff(self, b):
        return b[:4] == b"TOY2"

    def write(self, t, meta):
        entries, payload = [], b""
        for k in sorted(t):
            a = np.ascontiguousarray(t[k])
            payload += b"\0" * (-len(payload) % 64)
            entries.append({"name": k, "dtype": a.dtype.str, "shape": list(a.shape), "off": len(payload)})
            payload += a.tobytes()
        h = json.dumps({"meta": meta, "tensors": entries}, sort_keys=True).encode()
        return b"TOY2" + struct.pack("<I", len(h)) + h + payload

    def read(self, b):
        n = struct.unpack("<I", b[4:8])[0]
        h = json.loads(b[8:8 + n])
        p = b[8 + n:]
        t = {}
        for e in h["tensors"]:
            dt = np.dtype(e["dtype"])
            cnt = int(np.prod(e["shape"])) if e["shape"] else 1
            t[e["name"]] = np.frombuffer(p, dt, cnt, e["off"]).reshape(e["shape"])
        return Decoded(t, h["meta"], self.name)


T = {"w": np.arange(-8, 8, dtype=np.int8).reshape(4, 4), "s": np.array([0.5, 0.25], np.float16)}
META = {"arch": "toy", "source": "unit-test"}


def test_legacy_loads_to_same_contents_not_same_bytes():
    old_blob, new_blob = OldFormat.write(T, META), NewFormat().write(T, META)
    assert old_blob != new_blob
    a = read_any(old_blob, [OldFormat(), NewFormat()])
    b = read_any(new_blob, [OldFormat(), NewFormat()])
    assert (a.fmt, b.fmt) == ("old", "new")
    assert differences(a, b) == []


def test_one_changed_value_is_located():
    t2 = dict(T, w=T["w"].copy())
    t2["w"][2, 1] = 99
    d = differences(Decoded(T, META), Decoded(t2, META))
    assert len(d) == 1 and d[0].where == "w" and "element 9" in d[0].what


def test_new_writer_deterministic():
    h1 = check_writer(NewFormat(), NewFormat(), T, META)
    assert h1 == check_writer(NewFormat(), NewFormat(), T, META)

    class Flaky(NewFormat):
        n = 0

        def write(self, t, meta):
            Flaky.n += 1
            return super().write(t, {**meta, "written": Flaky.n})

    with pytest.raises(AssertionError):
        check_writer(Flaky(), NewFormat(), T, META)
