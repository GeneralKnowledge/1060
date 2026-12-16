"""Standard-library checker for the JSON Schema subset the contracts use (Python side of the conformance tests).

Keywords: type (or list), enum, const, properties, required, additionalProperties (bool or schema),
minProperties, pattern, minLength, maxLength, minimum, maximum, exclusiveMinimum, items, minItems,
allOf, anyOf, oneOf, not, $ref ("#/$defs/x" or "file.schema.json#/$defs/x"). Unknown keywords are
refused when a schema is loaded, so a schema can't silently use something only one runtime checks.
The Rust side (ixOS entity-core tests/contracts.rs) implements the same subset and the same refusal."""
import json
import os
import re

KNOWN = {"$id", "title", "description", "$defs", "type", "enum", "const", "properties", "required",
         "additionalProperties", "minProperties", "pattern", "minLength", "maxLength", "minimum", "maximum",
         "exclusiveMinimum", "items", "minItems", "allOf", "anyOf", "oneOf", "not", "$ref", "format"}
# "format" is an annotation in tool arg schemas (relative_path | url); the tool runtimes check it, not this file.


def _is_type(v, t):
    if t == "null":
        return v is None
    if t == "boolean":
        return isinstance(v, bool)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "string":
        return isinstance(v, str)
    if t == "array":
        return isinstance(v, list)
    if t == "object":
        return isinstance(v, dict)
    raise ValueError(f"unknown type {t}")


def _eq(a, b):
    """JSON equality: 1 == 1.0 but True != 1."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_eq(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


class Schemas:
    def __init__(self, folder):
        self.docs = {}
        for f in sorted(os.listdir(folder)):
            if f.endswith(".schema.json"):
                with open(os.path.join(folder, f), encoding="utf-8") as fh:
                    self.docs[f] = json.load(fh)
        for name, doc in self.docs.items():
            self._audit(doc, name)

    def _audit(self, s, where):
        if isinstance(s, dict):
            bad = set(s) - KNOWN
            if bad:
                raise ValueError(f"{where}: unsupported keywords {sorted(bad)}")
            for k, v in s.items():
                if k in ("properties", "$defs"):
                    for kk, vv in v.items():
                        self._audit(vv, f"{where}/{k}/{kk}")
                elif k in ("items", "not", "additionalProperties") and isinstance(v, dict):
                    self._audit(v, f"{where}/{k}")
                elif k in ("allOf", "anyOf", "oneOf"):
                    for i, vv in enumerate(v):
                        self._audit(vv, f"{where}/{k}/{i}")

    def resolve(self, ref, base):
        file, _, frag = ref.partition("#")
        file = file or base
        node = self.docs[file]
        for part in [p for p in frag.split("/") if p]:
            node = node[part]
        return node, file

    def errors(self, ref, value):
        """'file.schema.json#/$defs/x' -> list of problems (empty = valid)."""
        schema, base = self.resolve(ref, None)
        out = []
        self._check(schema, value, "$", base, out)
        return out

    def _check(self, s, v, path, base, out):
        if "$ref" in s:
            t, b = self.resolve(s["$ref"], base)
            self._check(t, v, path, b, out)
        if "type" in s:
            ts = s["type"] if isinstance(s["type"], list) else [s["type"]]
            if not any(_is_type(v, t) for t in ts):
                out.append(f"{path}: expected {'|'.join(ts)}")
                return
        if "const" in s and not _eq(v, s["const"]):
            out.append(f"{path}: must be {json.dumps(s['const'])}")
        if "enum" in s and not any(_eq(v, e) for e in s["enum"]):
            out.append(f"{path}: not one of {s['enum']}")
        if isinstance(v, str):
            if "pattern" in s and not re.search(s["pattern"], v):
                out.append(f"{path}: does not match {s['pattern']}")
            if "minLength" in s and len(v) < s["minLength"]:
                out.append(f"{path}: shorter than {s['minLength']}")
            if "maxLength" in s and len(v) > s["maxLength"]:
                out.append(f"{path}: longer than {s['maxLength']}")
        if _is_type(v, "number"):
            if "minimum" in s and v < s["minimum"]:
                out.append(f"{path}: below {s['minimum']}")
            if "maximum" in s and v > s["maximum"]:
                out.append(f"{path}: above {s['maximum']}")
            if "exclusiveMinimum" in s and v <= s["exclusiveMinimum"]:
                out.append(f"{path}: not above {s['exclusiveMinimum']}")
        if isinstance(v, list):
            if "minItems" in s and len(v) < s["minItems"]:
                out.append(f"{path}: fewer than {s['minItems']} items")
            if "items" in s:
                for i, x in enumerate(v):
                    self._check(s["items"], x, f"{path}[{i}]", base, out)
        if isinstance(v, dict):
            if "minProperties" in s and len(v) < s["minProperties"]:
                out.append(f"{path}: fewer than {s['minProperties']} properties")
            for k in s.get("required", []):
                if k not in v:
                    out.append(f"{path}.{k}: missing")
            props = s.get("properties", {})
            for k, x in v.items():
                if k in props:
                    self._check(props[k], x, f"{path}.{k}", base, out)
                elif "additionalProperties" in s:
                    ap = s["additionalProperties"]
                    if ap is False:
                        out.append(f"{path}.{k}: unexpected")
                    elif isinstance(ap, dict):
                        self._check(ap, x, f"{path}.{k}", base, out)
        for sub in s.get("allOf", []):
            self._check(sub, v, path, base, out)
        if "anyOf" in s and not any(self._ok(sub, v, base) for sub in s["anyOf"]):
            out.append(f"{path}: matches none of anyOf")
        if "oneOf" in s:
            n = sum(self._ok(sub, v, base) for sub in s["oneOf"])
            if n != 1:
                out.append(f"{path}: matches {n} of oneOf (need exactly 1)")
        if "not" in s and self._ok(s["not"], v, base):
            out.append(f"{path}: matches a forbidden shape")

    def _ok(self, s, v, base):
        o = []
        self._check(s, v, "$", base, o)
        return not o
