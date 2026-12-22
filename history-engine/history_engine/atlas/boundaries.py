"""Static boundary check for Living Atlas (docs/living-atlas-architecture.md, "Interfaces").

The simulation (world, people, simulation) produces a feed; the experience (exporter + Godot client) reads it.
This check fails when a dependency runs the wrong way:

1. simulation code imports the atlas (presentation leaking into the world);
2. the atlas exporter imports simulation modules other than its listed entry points;
3. the Godot client loads anything but the feed, its kit, shaders, fonts and its own files, or uses process,
   network, scripting-bridge or file-writing APIs (except the audit report).

It is a STATIC check, not a sandbox. Python imports are read with `ast` (absolute and relative, at any depth in
the file); a dynamic import (`importlib`, `__import__`) is reported so it can't hide one. The client is scanned
recursively. What it cannot see: resource paths assembled at run time (the client's data folder is
`"res://" + <arg>`, allowed as a bare `res://`), and APIs not on the forbidden list. The independence test is what
proves outcomes; this check keeps the code from drifting toward breaking it.

    python -m history_engine.atlas.boundaries      # prints problems, exit 1 if any
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

PKG = "history_engine"
ROOT = Path(__file__).resolve().parents[1]          # history_engine/
CLIENT = ROOT.parent / "atlas_client"
ATLAS = f"{PKG}.atlas"

# the simulation modules the exporter may import: its entry points into the feed
EXPORTER_READS = {
    f"{PKG}.people.visual",       # village run under read-only hooks
    f"{PKG}.realm.world",         # realm region state
    f"{PKG}.realm.experiments",   # the region pack and its runs
    f"{PKG}.region.run",          # month_of
}
# client resource prefixes (each ends at a folder boundary, so res://data/ does not admit res://database/)
CLIENT_RES = re.compile(r"^res://(data(_[a-z0-9]+)?/|kit/|shaders/|fonts/)")
CLIENT_FILES = (".gd", ".tscn", ".tres", ".gdshader", ".godot", ".cfg")
CLIENT_SKIP = {".godot", "data", "kit"}           # generated or imported content, not client code
CLIENT_FORBIDDEN = ("OS.execute", "OS.create_process", "OS.shell_open", "OS.kill", "HTTPRequest", "HTTPClient",
                    "StreamPeerTCP", "TCPServer", "PacketPeerUDP", "UDPServer", "WebSocketPeer", "WebRTC",
                    "ENetMultiplayerPeer", "DirAccess.remove", "DirAccess.rename",
                    "DirAccess.make_dir", "DirAccess.copy")
# in a web build the client may read two browser values (its URL options and the screen's pixel ratio); any other
# use of the JavaScript bridge is reported
_JS_OK = re.compile(r'JavaScriptBridge\.eval\("window\.(location\.search|devicePixelRatio) \|\| [^"]*"\)')
_RES = re.compile(r'"(res://[^"]*)"')
_WRITE = re.compile(r"FileAccess\.open\w*\([^)]*(WRITE|READ_WRITE)")


def _module_of(f: Path) -> str:
    parts = list(f.relative_to(ROOT.parent).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imports(f: Path) -> tuple[set[str], list[int]]:
    """Absolute module names a file imports (both `import x.y` and `from x import y`, relative resolved; for
    `from pkg import name` both pkg and pkg.name), and line numbers of dynamic imports."""
    tree = ast.parse(f.read_text(), str(f))
    here = _module_of(f).split(".")
    if f.name != "__init__.py":
        here = here[:-1]                                 # the file's package
    mods, dynamic = set(), []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = here[:len(here) - (node.level - 1)] if node.level else []
            pkg = ".".join(base + ([node.module] if node.module else []))
            subs = [f"{pkg}.{a.name}" for a in node.names if a.name != "*" and _is_module(f"{pkg}.{a.name}")]
            mods.update(subs or [pkg])                   # `from pkg import mod` imports mod; else pkg itself
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else getattr(fn, "id", "")
            if name in ("import_module", "__import__"):
                arg = node.args[0] if node.args else None
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and not arg.value.startswith("."):
                    mods.add(arg.value)                  # a literal name is checked like any import
                else:
                    dynamic.append(node.lineno)
    return mods, dynamic


def _is_module(name: str) -> bool:
    p = ROOT.parent / Path(*name.split("."))
    return p.with_suffix(".py").exists() or (p / "__init__.py").exists()


def check() -> list[str]:
    problems = []
    for f in sorted(ROOT.rglob("*.py")):
        rel = f.relative_to(ROOT)
        mods, dynamic = _imports(f)
        in_atlas = rel.parts[0] == "atlas"
        for line in dynamic:
            problems.append(f"{rel}:{line}: dynamic import; the boundary check cannot see what it loads")
        if not in_atlas:
            for m in sorted(mods):
                if m == ATLAS or m.startswith(ATLAS + "."):
                    problems.append(f"{rel}: simulation code imports the atlas ({m})")
            continue
        for m in sorted(mods):
            if not m.startswith(PKG + ".") or m == ATLAS or m.startswith(ATLAS + "."):
                continue                                  # stdlib, third party, or the atlas itself
            if _is_module(m) and m not in EXPORTER_READS:
                problems.append(f"{rel}: imports simulation module {m}, not a listed feed entry point")
    if not CLIENT.is_dir():
        return problems + [f"client folder missing: {CLIENT}"]
    for f in sorted(CLIENT.rglob("*")):
        rel = f.relative_to(CLIENT)
        if f.suffix not in CLIENT_FILES or not f.is_file() or set(rel.parts[:-1]) & CLIENT_SKIP:
            continue
        text = f.read_text(errors="replace")
        for path in _RES.findall(text):
            own = (CLIENT / path[len("res://"):]).is_file() and Path(path).suffix in CLIENT_FILES
            if path != "res://" and not own and not CLIENT_RES.match(path):
                problems.append(f"atlas_client/{rel}: loads {path}, outside the feed and client assets")
        for word in CLIENT_FORBIDDEN:
            if word in text:
                problems.append(f"atlas_client/{rel}: uses {word}; the client only reads the feed")
        for line in text.splitlines():
            if "JavaScriptBridge" in line and len(_JS_OK.findall(line)) != line.count("JavaScriptBridge"):
                problems.append(f"atlas_client/{rel}: uses the JavaScript bridge beyond reading URL options: {line.strip()}")
            if _WRITE.search(line) and 'args["audit"]' not in line:
                problems.append(f"atlas_client/{rel}: writes a file other than the audit report: {line.strip()}")
    return problems


def main() -> int:
    problems = check()
    for p in problems:
        print(p)
    print(f"{len(problems)} boundary problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
