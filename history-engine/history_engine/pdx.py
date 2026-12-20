"""Minimal reader for Paradox script files (the plain-text format CK3 uses).

Our own code, written from the public description of the format. It reads
files from a folder the user already has on their machine; it downloads
nothing. A block becomes a list of (key, operator, value) triples, where a
bare value has key None.
"""

from __future__ import annotations

import re

_TOKEN = re.compile(r'#[^\n]*|"((?:[^"\\]|\\.)*)"|([{}])|([<>!=?]=?)|([^\s{}=<>!?#"]+)')


def parse(text: str) -> list:
    stack: list[list] = [[]]
    key = op = None
    pending: list = []            # (key, op) waiting for a block to close
    for m in _TOKEN.finditer(text):
        tok = m.group(0)
        if tok[0] == "#":
            continue
        cur = stack[-1]
        if m.group(2):
            if tok == "{":
                pending.append((key, op))
                key = op = None
                stack.append([])
            elif len(stack) > 1:
                block = stack.pop()
                k, o = pending.pop()
                stack[-1].append((k, o or "=", block) if k is not None else (None, None, block))
            continue
        if m.group(3):
            if key is None and cur and cur[-1][0] is None and not isinstance(cur[-1][2], list):
                key = cur.pop()[2]
            op = tok
            continue
        val = m.group(1) if m.group(1) is not None else tok
        if key is not None and op is not None:
            cur.append((key, op, val))
            key = op = None
        else:
            cur.append((None, None, val))
    while len(stack) > 1:         # unbalanced file: close what is open
        block = stack.pop()
        k, o = pending.pop()
        stack[-1].append((k, o or "=", block))
    return stack[0]


def get(block: list, key: str, default=None):
    for k, _, v in block:
        if k == key:
            return v
    return default


def get_all(block: list, key: str) -> list:
    return [v for k, _, v in block if k == key]


DATE = re.compile(r"^(\d{1,4})\.(\d{1,2})\.(\d{1,2})$")


def date(s) -> tuple | None:
    m = DATE.match(s) if isinstance(s, str) else None
    return (int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
