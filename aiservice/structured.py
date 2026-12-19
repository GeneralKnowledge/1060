"""Structured output: read a JSON answer and check it against the schema that was asked for.

serve.py and llama-server both enforce a schema while decoding, but a reply can still be cut off at max_tokens, wrapped
in a code fence or a <think> block (other servers), or come from a server that ignored response_format. So the client
always parses and validates on its side; the server's enforcement is a speed-up, not the guarantee.

validate() covers the JSON-schema subset these projects use: type (incl. lists of types), enum, const, required,
properties, additionalProperties, items, minItems, maxItems, minLength, maxLength, minimum, maximum,
exclusiveMinimum, exclusiveMaximum, anyOf, oneOf, allOf. Other keywords are ignored (listed by unsupported_keywords()).
"""
from __future__ import annotations

import json
import re

_THINK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL)
_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)

SUPPORTED = {"type", "enum", "const", "required", "properties", "additionalProperties", "items", "minItems", "maxItems",
             "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "anyOf", "oneOf",
             "allOf", "title", "description", "default", "$schema", "examples"}


def strip_think(text: str) -> str:
    text = text or ""
    if "</think>" in text and "<think>" not in text:   # template opened the block in the prompt
        text = text.split("</think>", 1)[1]
    return _THINK.sub("", text).strip()


def extract_json(text: str):
    """The first JSON object or array in the answer. Raises ValueError with a reason."""
    t = strip_think(text)
    m = _FENCE.search(t)
    if m:
        t = m.group(1).strip()
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON object in the answer")
    try:
        obj, _ = json.JSONDecoder().raw_decode(t[min(starts):])
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON ({e.msg} at {e.pos})") from None
    return obj


_TYPES = {"string": str, "boolean": bool, "object": dict, "array": list, "null": type(None)}


def _is_type(v, t):
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    return isinstance(v, _TYPES.get(t, object))


def validate(obj, schema, path="$") -> list[str]:
    """Errors as 'path: message' strings; [] when obj fits the schema."""
    if schema is True or schema is None or schema == {}:
        return []
    if schema is False:
        return [f"{path}: not allowed"]
    errs = []
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_is_type(obj, x) for x in types):
            return [f"{path}: expected {'/'.join(types)}, got {type(obj).__name__}"]
    if "enum" in schema and obj not in schema["enum"]:
        errs.append(f"{path}: {obj!r} is not one of {schema['enum']!r}"[:200])
    if "const" in schema and obj != schema["const"]:
        errs.append(f"{path}: must be {schema['const']!r}")
    if isinstance(obj, str):
        if "maxLength" in schema and len(obj) > schema["maxLength"]:
            errs.append(f"{path}: longer than {schema['maxLength']}")
        if "minLength" in schema and len(obj) < schema["minLength"]:
            errs.append(f"{path}: shorter than {schema['minLength']}")
    if _is_type(obj, "number"):
        for k, ok in (("minimum", lambda a, b: a >= b), ("maximum", lambda a, b: a <= b),
                      ("exclusiveMinimum", lambda a, b: a > b), ("exclusiveMaximum", lambda a, b: a < b)):
            if k in schema and not ok(obj, schema[k]):
                errs.append(f"{path}: {k} {schema[k]}")
    if isinstance(obj, dict):
        props = schema.get("properties") or {}
        for k in schema.get("required") or []:
            if k not in obj:
                errs.append(f"{path}: missing {k!r}")
        extra = schema.get("additionalProperties", True)
        for k, v in obj.items():
            if k in props:
                errs += validate(v, props[k], f"{path}.{k}")
            elif extra is False:
                errs.append(f"{path}: unexpected {k!r}")
            elif isinstance(extra, dict):
                errs += validate(v, extra, f"{path}.{k}")
    if isinstance(obj, list):
        if "minItems" in schema and len(obj) < schema["minItems"]:
            errs.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(obj) > schema["maxItems"]:
            errs.append(f"{path}: more than {schema['maxItems']} items")
        if isinstance(schema.get("items"), dict):
            for i, v in enumerate(obj):
                errs += validate(v, schema["items"], f"{path}[{i}]")
    if "anyOf" in schema and not any(not validate(obj, s, path) for s in schema["anyOf"]):
        errs.append(f"{path}: matches none of anyOf")
    if "oneOf" in schema and sum(not validate(obj, s, path) for s in schema["oneOf"]) != 1:
        errs.append(f"{path}: must match exactly one of oneOf")
    for s in schema.get("allOf") or []:
        errs += validate(obj, s, path)
    return errs


def unsupported_keywords(schema) -> set[str]:
    """Keywords in the schema (recursively) that validate() does not check."""
    out = set()
    if isinstance(schema, dict):
        out |= set(schema) - SUPPORTED
        for k in ("items", "additionalProperties"):
            out |= unsupported_keywords(schema.get(k))
        for v in (schema.get("properties") or {}).values():
            out |= unsupported_keywords(v)
        for k in ("anyOf", "oneOf", "allOf"):
            for s in schema.get(k) or []:
                out |= unsupported_keywords(s)
    return out
