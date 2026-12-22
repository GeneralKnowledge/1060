"""Boundary check for Living Atlas (docs/living-atlas-architecture.md, "Interfaces").

The simulation (world, people, simulation) produces a feed; the experience (exporter + Godot client) reads it.
This check fails when a dependency runs the wrong way:

1. simulation code imports the atlas (presentation leaking into the world);
2. the atlas exporter reaches into simulation modules other than its listed entry points;
3. the Godot client loads anything but the feed, its kit, shaders, fonts and its own scripts, or talks to the
   outside world (processes, network) or writes files other than the audit report.

    python -m history_engine.atlas.boundaries      # prints problems, exit 1 if any
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # history_engine/
CLIENT = ROOT.parent / "atlas_client"

# the simulation modules the exporter may read from: its entry points into the feed
EXPORTER_READS = {
    "people.visual",       # village run under read-only hooks
    "realm.world",         # realm region state
    "realm.experiments",   # the region pack and its runs
    "region.run",          # month_of
}
CLIENT_RES = ("res://data", "res://kit/", "res://shaders/", "res://fonts/", "res://main.gd", "res://figures.gd",
              "res://sprite_people.gd", "res://main.tscn")   # bare "res://" is allowed: the data folder is joined at run time
CLIENT_FORBIDDEN = ("OS.execute", "OS.create_process", "HTTPRequest", "HTTPClient", "StreamPeerTCP", "PacketPeerUDP",
                    "WebSocketPeer")

_ATLAS_IMPORT = re.compile(r"^\s*(from\s+(\.\.atlas|history_engine\.atlas)\b|import\s+history_engine\.atlas\b)", re.M)
_REL_IMPORT = re.compile(r"^\s*from\s+\.\.([\w.]+)\s+import\s+([\w, ]+)", re.M)
_RES = re.compile(r'"(res://[^"]*)"')


def check() -> list[str]:
    problems = []
    for f in sorted(ROOT.rglob("*.py")):
        rel = f.relative_to(ROOT)
        if rel.parts[0] == "atlas":
            continue
        if _ATLAS_IMPORT.search(f.read_text()):
            problems.append(f"{rel}: simulation code imports the atlas")
    for f in sorted((ROOT / "atlas").glob("*.py")):
        for pkg, names in _REL_IMPORT.findall(f.read_text()):
            mods = {pkg} if "." in pkg else {f"{pkg}.{n.split(' as ')[0].strip()}" for n in names.split(",")}
            for m in mods:
                if m not in EXPORTER_READS:
                    problems.append(f"atlas/{f.name}: reads simulation module {m!r}, not a listed feed entry point")
    for f in sorted(list(CLIENT.glob("*.gd")) + list(CLIENT.glob("*.tscn"))):
        text = f.read_text()
        for path in _RES.findall(text):
            if path != "res://" and not path.startswith(CLIENT_RES):
                problems.append(f"atlas_client/{f.name}: loads {path}, outside the feed and client assets")
        for word in CLIENT_FORBIDDEN:
            if word in text:
                problems.append(f"atlas_client/{f.name}: uses {word}; the client only reads the feed")
        for line in text.splitlines():
            if "FileAccess.open" in line and "WRITE" in line and '"audit"' not in line:
                problems.append(f"atlas_client/{f.name}: writes a file other than the audit report: {line.strip()}")
    return problems


def main() -> int:
    problems = check()
    for p in problems:
        print(p)
    print(f"{len(problems)} boundary problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
