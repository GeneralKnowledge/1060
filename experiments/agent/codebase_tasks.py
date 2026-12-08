"""Codebase tasks: real open gaps in our own inference server, handed to the agent as a coding job.

The agent gets `json_constraint.py`, cut from experiments/llmasm/bonsai/serve.py (frozen copy, json_constraint_seed.txt) (the JSON-schema
prefix checker bonsai_serve uses for response_format json_schema), plus a small test file for what already
works. Each task is a schema keyword family the checker ignores today. Hidden tests check the new behaviour
and that the old behaviour still holds; they fail on the unchanged file.

Same shape as tasks.py (spec / hidden / reference), plus `files` (seeded into the project) and `edits`
(the reference as (old, new) replacements on the seed, so the harness self-check also exercises `edit`).
"""
from pathlib import Path

# Frozen copy of serve.py's checker as it was when the test was made (gkdu7e 28fce71): serve.py has since been
# fixed with the json_enums reference, so cutting from the live file would hand the agent the answer.
SERVE = Path(__file__).resolve().parent / "json_constraint_seed.txt"
START = "# ------------------------------------------------------------------ JSON-schema prefix checker"
END = "# ------------------------------------------------------------------ reasoning / content split"


def seed_module():
    src = SERVE.read_text()
    body = src[src.index(START):src.index(END)].rstrip() + "\n"
    return ('"""JSON-schema prefix checker for constrained decoding (from experiments/llmasm/bonsai/serve.py)."""\n'
            "import re\n\n\n" + body)


SEED_TESTS = r'''import unittest

from json_constraint import Constraint, JsonState


def accepts(schema, text):
    js = JsonState(schema)
    return all(js.feed(c) for c in text)


def complete(schema, text):
    js = JsonState(schema)
    return all(js.feed(c) for c in text) and js.done


ACTION = {"type": "object",
          "properties": {"action": {"enum": ["write", "read"]}, "path": {"type": "string", "maxLength": 5}},
          "required": ["action", "path"]}


class Existing(unittest.TestCase):
    def test_object_in_schema_order(self):
        self.assertTrue(complete(ACTION, '{"action": "read", "path": "a.py"}'))
        self.assertFalse(accepts(ACTION, '{"path": "a.py"'))

    def test_string_enum(self):
        self.assertFalse(accepts(ACTION, '{"action": "delete"'))

    def test_max_length(self):
        self.assertFalse(accepts(ACTION, '{"action": "read", "path": "abcdef"'))

    def test_array_of_integers(self):
        s = {"type": "array", "items": {"type": "integer"}}
        self.assertTrue(complete(s, "[1, 2, 3]"))
        self.assertFalse(accepts(s, "[1.5"))

    def test_try_bytes(self):
        c = Constraint(ACTION).try_bytes(b'{"action": "write", "path": "')
        self.assertIsNotNone(c)
        self.assertIsNotNone(c.try_bytes(b"x.py"))
        self.assertIsNone(c.try_bytes(b"toolong"))


if __name__ == "__main__":
    unittest.main()
'''

HELPERS = r'''
import unittest

from json_constraint import Constraint, JsonState


def accepts(schema, text):
    js = JsonState(schema)
    return all(js.feed(c) for c in text)


def complete(schema, text):
    js = JsonState(schema)
    return all(js.feed(c) for c in text) and js.done


def via_bytes(schema, *chunks):
    """Feed token-like byte chunks through Constraint.try_bytes (the server's path); None if refused."""
    c = Constraint(schema)
    for ch in chunks:
        c = c.try_bytes(ch)
        if c is None:
            return None
    return c


ACTION = {"type": "object",
          "properties": {"action": {"enum": ["write", "read"]}, "path": {"type": "string", "maxLength": 5}},
          "required": ["action", "path"]}


class StillWorks(unittest.TestCase):
    def test_object_order_and_enum(self):
        self.assertTrue(complete(ACTION, '{"action": "read", "path": "a.py"}'))
        self.assertFalse(accepts(ACTION, '{"path": "a.py"'))
        self.assertFalse(accepts(ACTION, '{"action": "delete"'))
        self.assertFalse(accepts(ACTION, '{"action": "read"}'))

    def test_strings_numbers_literals(self):
        s = {"type": "object", "properties": {"s": {"type": "string", "maxLength": 3}, "n": {"type": "number"},
                                               "b": {"type": "boolean"}, "z": {"type": "null"}}}
        self.assertTrue(complete(s, '{"s": "a\\"b", "n": -1.5e3, "b": false, "z": null}'))
        self.assertFalse(accepts(s, '{"s": "abcd"'))
        self.assertFalse(accepts(s, '{"s": "a", "n": 01'))
        self.assertFalse(accepts(s, '{"s": "a", "n": 1, "b": nul'))

    def test_arrays_plain(self):
        s = {"type": "array", "items": {"type": "integer"}}
        self.assertTrue(complete(s, "[]"))
        self.assertTrue(complete(s, "[1, 2, 3]"))
        self.assertTrue(complete(s, "[ 1 ,2 ]"))
        self.assertFalse(accepts(s, "[1.5"))
        self.assertFalse(accepts(s, '["a"'))

    def test_try_bytes_fast_path(self):
        c = via_bytes(ACTION, b'{"action": "write", "path": "')
        self.assertIsNotNone(c)
        self.assertIsNotNone(c.try_bytes(b"x.py"))
        self.assertIsNone(c.try_bytes(b"toolong"))
        self.assertIsNotNone(via_bytes(ACTION, b'{"action": "write", "path": "', "é".encode()[:1]))
'''

ARRAYS_SPEC = """`json_constraint.py` is the JSON-schema checker that our inference server (serve.py) uses for constrained
decoding: `JsonState.feed(c)` says, one character at a time, whether the text so far can still become a JSON value
that matches the schema (False = refuse that character), and `done` turns True once a complete top-level value has
been read. `Constraint.try_bytes` wraps it for multi-byte tokens and has a fast path for plain text inside a string.
`test_json_constraint.py` tests what already works.

The checker ignores three common schema keywords. Add them:
- `minItems` on arrays: the array may not be closed with `]` while it has fewer than minItems items.
- `maxItems` on arrays: once the array has maxItems items, no further item may start (no `,`); with maxItems 0 only
  an empty array is allowed.
- `minLength` on strings: the closing quote is refused until the string has at least minLength characters. Count
  characters the way maxLength is already counted: an escape such as `\\n` or `\\u00e9` is one character, and a
  multi-byte UTF-8 character is one character.

Everything that works today must keep working, including the `Constraint.try_bytes` fast path. Change the existing
code (prefer small `edit` actions over rewriting the whole file), keep the existing tests passing, and add tests for
the new keywords to test_json_constraint.py."""

ARRAYS_HIDDEN = HELPERS + r'''

class MinMaxItems(unittest.TestCase):
    def test_min_items(self):
        s = {"type": "array", "items": {"type": "integer"}, "minItems": 2}
        self.assertFalse(accepts(s, "[]"))
        self.assertFalse(accepts(s, "[1]"))
        self.assertFalse(accepts(s, "[1 ]"))
        self.assertTrue(complete(s, "[1, 2]"))
        self.assertTrue(complete(s, "[1,2,3]"))

    def test_max_items(self):
        s = {"type": "array", "items": {"type": "integer"}, "maxItems": 2}
        self.assertTrue(complete(s, "[]"))
        self.assertTrue(complete(s, "[1, 2]"))
        self.assertFalse(accepts(s, "[1, 2,"))
        self.assertFalse(accepts(s, "[1,2,3]"))

    def test_max_items_zero(self):
        s = {"type": "array", "maxItems": 0}
        self.assertTrue(complete(s, "[]"))
        self.assertTrue(complete(s, "[ ]"))
        self.assertFalse(accepts(s, "[1"))
        self.assertFalse(accepts(s, '["'))

    def test_both_nested_in_object(self):
        s = {"type": "object", "properties": {"tags": {"type": "array", "items": {"type": "string"},
                                                       "minItems": 1, "maxItems": 2}},
             "required": ["tags"]}
        self.assertFalse(accepts(s, '{"tags": []'))
        self.assertTrue(complete(s, '{"tags": ["a"]}'))
        self.assertTrue(complete(s, '{"tags": ["a", "b"]}'))
        self.assertFalse(accepts(s, '{"tags": ["a", "b", '))

    def test_arrays_of_arrays(self):
        s = {"type": "array", "items": {"type": "array", "items": {"type": "integer"}, "maxItems": 1}, "minItems": 2}
        self.assertTrue(complete(s, "[[1], []]"))
        self.assertFalse(accepts(s, "[[1, 2]"))
        self.assertFalse(accepts(s, "[[1]]"))

    def test_via_bytes(self):
        s = {"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 2}
        self.assertIsNone(via_bytes(s, b"[]"))
        self.assertIsNotNone(via_bytes(s, b"[1", b", 2", b"]"))
        self.assertIsNone(via_bytes(s, b"[1", b", 2", b", 3"))


class MinLength(unittest.TestCase):
    S = {"type": "object", "properties": {"name": {"type": "string", "minLength": 3, "maxLength": 5}},
         "required": ["name"]}

    def test_min_length(self):
        self.assertFalse(accepts(self.S, '{"name": "ab"'))
        self.assertFalse(accepts(self.S, '{"name": ""'))
        self.assertTrue(complete(self.S, '{"name": "abc"}'))
        self.assertTrue(complete(self.S, '{"name": "abcde"}'))
        self.assertFalse(accepts(self.S, '{"name": "abcdef'))

    def test_escapes_count_as_one(self):
        self.assertTrue(complete(self.S, '{"name": "a\\nb"}'))
        self.assertFalse(accepts(self.S, '{"name": "\\u00e9b"'))
        self.assertTrue(complete(self.S, '{"name": "\\u00e9bc"}'))

    def test_top_level_string(self):
        s = {"type": "string", "minLength": 1}
        self.assertFalse(accepts(s, '""'))
        self.assertTrue(complete(s, '"x"'))

    def test_fast_path_counts(self):
        self.assertIsNone(via_bytes(self.S, b'{"name": "', b"ab", b'"'))
        self.assertIsNotNone(via_bytes(self.S, b'{"name": "', b"ab", b"c", b'"}'))
        self.assertIsNone(via_bytes(self.S, b'{"name": "', "éé".encode(), b'"'))
        self.assertIsNotNone(via_bytes(self.S, b'{"name": "', "ééé".encode(), b'"}'))

    def test_keys_and_enums_unaffected(self):
        s = {"type": "object", "properties": {"k": {"enum": ["x", "yy"], "minLength": 1}}, "required": ["k"]}
        self.assertTrue(complete(s, '{"k": "x"}'))
        self.assertFalse(accepts(s, '{"k": "z"'))


if __name__ == "__main__":
    unittest.main()
'''

ARRAYS_EDITS = [
    ('''            if c == '"':
                if f["opts"] is not None and f["buf"] not in f["opts"]:
                    return False
''', '''            if c == '"':
                if f["opts"] is not None and f["buf"] not in f["opts"]:
                    return False
                if not f["key"] and f["n"] < f["s"].get("minLength", 0):
                    return False
'''),
    ('''        if t == "A":
            st = f["st"]
            if st == "start" and c == "]":
                self._value_done()
                return True
            if st == "comma" and c == "]":
                self._value_done()
                return True
            if st == "comma" and c == ",":
                f["st"] = "next"
                return True
            if st in ("start", "next"):
''', '''        if t == "A":
            st = f["st"]
            lo, hi = f["s"].get("minItems", 0), f["s"].get("maxItems")
            if st in ("start", "comma") and c == "]":
                if f["n"] < lo:
                    return False
                self._value_done()
                return True
            if st == "comma" and c == ",":
                if hi is not None and f["n"] >= hi:
                    return False
                f["st"] = "next"
                return True
            if st in ("start", "next"):
                if hi is not None and f["n"] >= hi:
                    return False
'''),
]

ENUMS_SPEC = """`json_constraint.py` is the JSON-schema checker that our inference server (serve.py) uses for constrained
decoding: `JsonState.feed(c)` says, one character at a time, whether the text so far can still become a JSON value
that matches the schema (False = refuse that character), and `done` turns True once a complete top-level value has
been read. `Constraint.try_bytes` wraps it for multi-byte tokens. `test_json_constraint.py` tests what already works.

Bug: `enum` and `const` only constrain strings. If any listed value is not a string, for example
`{"enum": [1, 2, 10]}`, `{"const": true}` or `{"enum": ["auto", null]}`, the checker accepts ANY JSON value there.
Fix it so that enum/const values that are numbers, true, false or null (alone or mixed with strings) accept exactly
the listed values and nothing else:
- A listed number matches when the text is exactly how Python's `json.dumps` writes it: enum [1, 2.5, -3] allows
  `1`, `2.5` and `-3`, but not `1.0`, `01`, `2.50` or `3`.
- In a mixed list, each string still has to match exactly (`"auto"`), and `null` matches only `null`.
- Values that are arrays or objects inside an enum may stay unconstrained (accept anything), as today.
- Enums whose values are all strings must behave exactly as now.
- As elsewhere, a number ends at the character after it (`,`, `]`, `}` or whitespace): with enum [1, 10],
  `1` followed by `0` must still be allowed, and `1` followed by `,` ends the value.

Change the existing code (prefer small `edit` actions over rewriting the whole file), keep the existing tests
passing, and add tests for the fix to test_json_constraint.py."""

ENUMS_HIDDEN = HELPERS + r'''

def obj(sub):
    return {"type": "object", "properties": {"v": sub}, "required": ["v"]}


def arr(sub):
    return {"type": "array", "items": sub}


class NumberEnums(unittest.TestCase):
    def test_numbers(self):
        s = obj({"enum": [1, 2, 10]})
        self.assertTrue(complete(s, '{"v": 1}'))
        self.assertTrue(complete(s, '{"v": 10}'))
        self.assertTrue(complete(s, '{"v": 2 }'))
        self.assertFalse(accepts(s, '{"v": 3'))
        self.assertFalse(accepts(s, '{"v": 12'))
        self.assertFalse(accepts(s, '{"v": 100'))
        self.assertFalse(accepts(s, '{"v": "1"'))
        self.assertFalse(accepts(s, '{"v": true'))

    def test_exact_spelling(self):
        s = arr({"enum": [1, 2.5, -3]})
        self.assertTrue(complete(s, "[1, 2.5, -3]"))
        self.assertFalse(accepts(s, "[1.0"))
        self.assertFalse(accepts(s, "[2.50"))
        self.assertFalse(accepts(s, "[3"))
        self.assertFalse(accepts(s, "[-1"))
        self.assertFalse(accepts(s, "[01"))

    def test_prefix_then_end(self):
        s = arr({"enum": [1, 10]})
        self.assertTrue(complete(s, "[1,10]"))
        self.assertTrue(complete(s, "[10, 1]"))
        self.assertFalse(accepts(s, "[101"))


class LiteralEnums(unittest.TestCase):
    def test_const_true(self):
        s = obj({"const": True})
        self.assertTrue(complete(s, '{"v": true}'))
        self.assertFalse(accepts(s, '{"v": false'))
        self.assertFalse(accepts(s, '{"v": null'))
        self.assertFalse(accepts(s, '{"v": 1'))

    def test_mixed_string_null(self):
        s = arr({"enum": ["auto", None]})
        self.assertTrue(complete(s, '["auto", null]'))
        self.assertFalse(accepts(s, '["aut"]'))
        self.assertFalse(accepts(s, '["other"'))
        self.assertFalse(accepts(s, "[true"))
        self.assertFalse(accepts(s, "[1"))

    def test_mixed_number_and_string(self):
        s = arr({"enum": [1, "1", False]})
        self.assertTrue(complete(s, '[1, "1", false]'))
        self.assertFalse(accepts(s, '["2"'))
        self.assertFalse(accepts(s, "[true"))
        self.assertFalse(accepts(s, "[2"))

    def test_top_level_literal(self):
        self.assertTrue(complete({"enum": [None, False]}, "null"))
        self.assertFalse(accepts({"enum": [None, False]}, "true"))

    def test_string_enums_unchanged(self):
        s = arr({"enum": ["a", "ab"]})
        self.assertTrue(complete(s, '["a", "ab"]'))
        self.assertFalse(accepts(s, '["b"'))
        self.assertFalse(accepts(s, "[1"))

    def test_via_bytes(self):
        s = obj({"enum": [1, 10, None]})
        self.assertIsNotNone(via_bytes(s, b'{"v": ', b"1", b"0", b"}"))
        self.assertIsNone(via_bytes(s, b'{"v": ', b"11"))
        self.assertIsNotNone(via_bytes(s, b'{"v": null}'))
        self.assertIsNone(via_bytes(s, b'{"v": "x'))


if __name__ == "__main__":
    unittest.main()
'''

ENUMS_EDITS = [
    ('''import re
''', '''import json
import re
'''),
    ('''    def _start_value(self, c, s):
        kinds = self._kinds(s)
''', '''    def _start_value(self, c, s):
        if ("enum" in s or "const" in s) and self._kinds(s) is None:
            vals = s["enum"] if "enum" in s else [s["const"]]
            if not any(isinstance(v, (list, dict)) for v in vals):
                opts = [json.dumps(v, ensure_ascii=False) for v in vals]
                if not any(o.startswith(c) for o in opts):
                    return False
                self.stack[-1] = {"t": "E", "buf": c, "opts": opts}
                self._enum_check_end()
                return True
        kinds = self._kinds(s)
'''),
    ('''        if t == "L":
''', '''        if t == "E":
            b = f["buf"] + c
            if any(o.startswith(b) for o in f["opts"]):
                f["buf"] = b
                self._enum_check_end()
                return True
            if f["buf"] not in f["opts"]:
                return False
            self._value_done()
            if self.done:
                return False
            return self.feed(c)
        if t == "L":
'''),
    ('''    @staticmethod
    def _str_len_ok(f):
''', '''    def _enum_check_end(self):
        f = self.stack[-1]
        if f["buf"] in f["opts"] and not any(o != f["buf"] and o.startswith(f["buf"]) for o in f["opts"]):
            if not f["buf"][-1].isdigit():
                self._value_done()
                self.ws = 0

    @staticmethod
    def _str_len_ok(f):
'''),
]


def _task(tid, level, spec, hidden, edits):
    return {"id": tid, "level": level, "spec": spec, "hidden": hidden, "edits": edits,
            "files": lambda: {"json_constraint.py": seed_module(), "test_json_constraint.py": SEED_TESTS},
            "max_steps": 24}


CODEBASE_TASKS = [
    _task("json_arrays", 2, ARRAYS_SPEC, ARRAYS_HIDDEN, ARRAYS_EDITS),
    _task("json_enums", 3, ENUMS_SPEC, ENUMS_HIDDEN, ENUMS_EDITS),
]
