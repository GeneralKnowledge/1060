"""JsonState.forced_text: where the engine's candidates hold no allowed key, the server writes the schema's next
name instead of stopping mid-JSON (the RW1 gate's final replies ended at '"claims": [ { "'). CPU only."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import serve  # noqa: E402

S = lambda n: {"type": "string", "maxLength": n}  # noqa: E731
CLAIM = {"type": "object", "properties": {"text": S(300), "kind": {"enum": ["fact", "estimate", "guess"]},
                                          "chunk": S(20)}, "required": ["text", "kind", "chunk"]}
SCHEMA = {"type": "object", "properties": {"summary": S(400), "claim": {"enum": ["solved", "unsolved"]},
                                           "claims": {"type": "array", "items": CLAIM}},
          "required": ["summary", "claim", "claims"]}
bad = 0


def check(name, ok, detail=""):
    global bad
    bad += not ok
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else f" {detail}"))


js = serve.JsonState(SCHEMA)
pre = '{\n  "summary": "s",\n  "claim": "solved",\n  "claims": [\n    {\n      "'
check("prefix accepted", all(js.feed(c) for c in pre))
check("key position forces the first required key", js.forced_text() == 'text"', repr(js.forced_text()))
j = serve.JsonState(SCHEMA)
[j.feed(c) for c in '{"summary": "s", "claim": "uns']
check("enum position forces the rest of the matching option", j.forced_text() == 'olved"', repr(j.forced_text()))
j = serve.JsonState(SCHEMA)
[j.feed(c) for c in '{"summary": "free te']
check("free string: nothing forced", j.forced_text() is None)

j = serve.JsonState({"type": "object", "properties": {"a": S(5)}, "required": ["a"]})
[j.feed(c) for c in '{"a": "abcde']
check("string at maxLength: closing quote forced", j.forced_text() == '"', repr(j.forced_text()))

# a model that never offers anything the schema allows except free text: everything else is forced
js = serve.JsonState(SCHEMA)
out = ""
for _ in range(200):
    if js.done:
        break
    piece = js.forced_text() or ("t\"" if js.in_free_string() else None)
    if piece is None:
        check("stubborn model completes", False, f"nothing forced after {out!r}")
        sys.exit(1)
    for c in piece:
        if not js.feed(c):
            check("stubborn model completes", False, f"rejected {c!r} after {out!r}")
            sys.exit(1)
    out += piece
try:
    o = json.loads(out)
    check("stubborn model completes a valid object", js.done and o["claim"] == "solved", out)
except ValueError as e:
    check("stubborn model completes a valid object", False, f"{e}: {out!r}")
print("ALL OK" if not bad else "SOME FAILED")
sys.exit(1 if bad else 0)
