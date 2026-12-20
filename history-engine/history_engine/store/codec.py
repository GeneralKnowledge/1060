"""World state as plain, versioned data (the snapshot format).

`encode(obj)` turns a live world (the `Village` and everything it holds) into
JSON-compatible data; `decode(data)` rebuilds an equal object graph. Unlike
pickle the result is readable, diffable and checked against an allow-list of
modules, and it is written with the model version that made it, so a snapshot
from other code is refused instead of silently restored (store.py).

Encoding rules:
- None, bool, int, float, str stay as they are (floats round-trip exactly);
- a tuple is {"$tu": [...]}; a list, dict, set or object is written once with
  an id ("$i") and any later reference to the same object is {"$r": id}, so
  shared objects (a household held by the economy and by the village) stay
  shared after a restore;
- dict items are pairs, because keys can be tuples;
- sets are stored sorted by their encoded form, so the same set always encodes
  the same way (the simulation does not depend on set order: tests check this);
- a defaultdict keeps its factory by name (a builtin type or a registered
  factory: see FACTORIES); a bound method is (object, name);
- an object of an allowed module is its class path and its `__dict__`.
"""

from __future__ import annotations

import collections
import hashlib
import importlib
import json
import types
import zlib

ALLOWED = ("history_engine.",)


def _dd_float():
    return collections.defaultdict(float)


# defaultdict factories that are lambdas in the engine, by the qualified name of the lambda; each maps to an
# equivalent module-level factory here, so a restored defaultdict behaves the same.
FACTORIES = {
    "Work.__init__.<locals>.<lambda>": ("dd_float", _dd_float),
}
BY_NAME = {"float": float, "int": int, "list": list, "dict": dict, "set": set, "str": str,
           "dd_float": _dd_float}


def _factory_name(f) -> str:
    if f is None:
        return "none"
    if isinstance(f, type) and f.__name__ in BY_NAME and BY_NAME[f.__name__] is f:
        return f.__name__
    if f is _dd_float:
        return "dd_float"
    q = getattr(f, "__qualname__", "")
    if q in FACTORIES:
        return FACTORIES[q][0]
    raise TypeError(f"defaultdict factory {q or f!r} is not registered in store.codec.FACTORIES")


class Encoder:
    def __init__(self):
        self.ids: dict[int, int] = {}
        self.keep: list = []           # keep encoded objects alive so their id() is not reused mid-encode

    def _ref(self, o):
        i = self.ids.get(id(o))
        if i is not None:
            return {"$r": i}
        i = len(self.ids)
        self.ids[id(o)] = i
        self.keep.append(o)
        return i

    def enc(self, o):
        if o is None or isinstance(o, (bool, int, float, str)):
            return o
        if type(o) is tuple:
            return {"$tu": [self.enc(x) for x in o]}
        r = self._ref(o)
        if isinstance(r, dict):
            return r
        if type(o) is list:
            return {"$i": r, "$l": [self.enc(x) for x in o]}
        if isinstance(o, (set, frozenset)):
            items = [self.enc(x) for x in o]
            items.sort(key=lambda x: json.dumps(x, sort_keys=True))
            return {"$i": r, "$s": items, **({"$fz": 1} if isinstance(o, frozenset) else {})}
        if isinstance(o, dict):
            out = {"$i": r, "$d": [[self.enc(k), self.enc(v)] for k, v in o.items()]}
            if type(o) is collections.defaultdict:
                out["$dd"] = _factory_name(o.default_factory)
            elif type(o) is collections.Counter:
                out["$c"] = 1
            elif type(o) is not dict:
                raise TypeError(f"unsupported dict type {type(o)}")
            return out
        if isinstance(o, types.MethodType):
            return {"$i": r, "$m": [self.enc(o.__self__), o.__func__.__name__]}
        t = type(o)
        if not t.__module__.startswith(ALLOWED):
            raise TypeError(f"cannot encode {t.__module__}.{t.__qualname__} (not an engine type)")
        if not hasattr(o, "__dict__") or hasattr(t, "__slots__"):
            raise TypeError(f"cannot encode {t.__qualname__}: no plain __dict__")
        return {"$i": r, "$o": f"{t.__module__}:{t.__qualname__}",
                "$a": [[k, self.enc(v)] for k, v in vars(o).items()]}


def encode(obj):
    return Encoder().enc(obj)


class Decoder:
    def __init__(self):
        self.objs: dict[int, object] = {}

    def dec(self, d):
        if d is None or isinstance(d, (bool, int, float, str)):
            return d
        if isinstance(d, list):          # never produced at top level by Encoder, but tolerate
            return [self.dec(x) for x in d]
        if "$r" in d:
            return self.objs[d["$r"]]
        if "$tu" in d:
            return tuple(self.dec(x) for x in d["$tu"])
        i = d["$i"]
        if "$l" in d:
            out = self.objs[i] = []
            out.extend(self.dec(x) for x in d["$l"])
            return out
        if "$s" in d:
            items = [self.dec(x) for x in d["$s"]]
            out = self.objs[i] = frozenset(items) if d.get("$fz") else set(items)
            return out
        if "$d" in d:
            if "$dd" in d:
                f = None if d["$dd"] == "none" else BY_NAME[d["$dd"]]
                out = collections.defaultdict(f)
            elif "$c" in d:
                out = collections.Counter()
            else:
                out = {}
            self.objs[i] = out
            for k, v in d["$d"]:
                out[self.dec(k)] = self.dec(v)
            return out
        if "$m" in d:
            target, name = d["$m"]
            obj = self.dec(target)
            out = self.objs[i] = getattr(obj, name)
            return out
        if "$o" in d:
            mod, qual = d["$o"].split(":")
            if not mod.startswith(ALLOWED):
                raise TypeError(f"refusing to build {mod}.{qual}")
            cls = importlib.import_module(mod)
            for part in qual.split("."):
                cls = getattr(cls, part)
            out = cls.__new__(cls)
            self.objs[i] = out
            for k, v in d["$a"]:
                out.__dict__[k] = self.dec(v)
            return out
        raise ValueError(f"bad encoded value {str(d)[:80]}")


def decode(data):
    return Decoder().dec(data)


def dumps(obj) -> bytes:
    """Encoded state as compact JSON bytes (not compressed)."""
    return json.dumps(encode(obj), separators=(",", ":"), allow_nan=True).encode()


def state_hash(obj) -> str:
    return hashlib.sha256(dumps(obj)).hexdigest()


def pack(obj, level: int = 6) -> bytes:
    return zlib.compress(dumps(obj), level)


def unpack(blob: bytes):
    return decode(json.loads(zlib.decompress(blob)))
