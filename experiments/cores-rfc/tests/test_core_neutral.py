"""The cores must stay domain-neutral, GPL-free and hardware-optional."""

import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORES = ("evolution_core", "compression_core")
BANNED = re.compile(r"\b(chess|stockfish|nnue|poker|pokerkit|deck|bb/100|mario|neat|retro|rom|elo|"
                    r"nvidia|cuda)\b", re.I)


def core_files():
    for c in CORES:
        for root, _, files in os.walk(os.path.join(HERE, c)):
            for f in files:
                if f.endswith(".py"):
                    yield os.path.join(root, f)


def test_no_domain_words_or_gpl_imports():
    hits = []
    for p in core_files():
        for i, line in enumerate(open(p), 1):
            if BANNED.search(line):
                hits.append(f"{os.path.relpath(p, HERE)}:{i}: {line.strip()}")
    assert not hits, "\n".join(hits)


def test_cores_do_not_import_each_other():
    for p in core_files():
        src = open(p).read()
        me = os.path.relpath(p, HERE).split(os.sep)[0]
        other = [c for c in CORES if c != me][0]
        assert f"import {other}" not in src and f"from {other}" not in src, p


def test_import_loads_no_optional_parts():
    code = ("import sys, evolution_core, compression_core; "
            "bad=[m for m in sys.modules if m.startswith(('evolution_core.resources','torch','chess'))]; "
            "print(bad); assert not bad")
    r = subprocess.run([sys.executable, "-c", code], cwd=HERE, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
