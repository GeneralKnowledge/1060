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

# the gate's last dead end: at maxLength the first byte of a multi-byte character was accepted as "unfinished", so
# neither the rest of it nor the closing quote fitted any more (replies ended on 跑 or 澄 exactly at the limit)
c = serve.Constraint({"type": "object", "properties": {"a": S(5)}, "required": ["a"]})
c = c.try_bytes('{"a": "abc'.encode())
c = c.try_bytes("跑".encode())                       # 4 characters
check("whole character inside the limit accepted", c is not None)
c2 = c.try_bytes("澄".encode()[:1])                  # lead byte of the 5th character: still fits
check("unfinished character that still fits accepted", c2 is not None)
c3 = c.try_bytes("x".encode())                       # now at the limit
check("at maxLength an unfinished character is refused", c3 is not None and c3.try_bytes("澄".encode()[:1]) is None)
check("at maxLength the closing quote fits", c3.try_bytes(b'"') is not None and c3.js.forced_text() == '"')

c4 = serve.Constraint({"type": "object", "properties": {"a": S(5)}, "required": ["a"]}).try_bytes(b'{"a": "abcde')
check("at maxLength an escape cannot start", c4.try_bytes(b"\\") is None and c4.try_bytes(b'"') is not None)
c5 = serve.Constraint({"type": "object", "properties": {"a": S(5)}, "required": ["a"]}).try_bytes(b'{"a": "abcd')
check("an escape that fits is fine", c5.try_bytes(b"\\u6f0c") is not None)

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
