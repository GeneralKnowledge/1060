"""DreamForge source: when DreamForge's studio writes a painting (ops.json), the broadcast plays its operation list.

The operation list is the renderer's real output (experiments/dreamforge/process/operations.py: the final painting IS
the replay of these operations), so drawing them one by one in the studio shows exactly how the picture was made.
DreamForge paints a 768 px image in about 4 s on the CPU; the broadcast plays the same operations back at
`ops_per_s` so people can watch, and the screen labels it as a playback of the renderer's operations, not as the
renderer working at that speed. Only ops.json files are served to the studio; nothing else in the folder is.
"""
from __future__ import annotations

import json
import os
import time

import events as E
from sources import Source


def find_ops(root):
    out = []
    for dp, _dn, fn in os.walk(root):
        if "ops.json" in fn:
            p = os.path.join(dp, "ops.json")
            out.append((os.path.getmtime(p), p))
    return sorted(out)


class DreamForgeSource(Source):
    name = "dreamforge"
    interval = 1.0

    def __init__(self, hub, root, ops_per_s=120.0, include_existing=False, loop_existing=False):
        super().__init__(hub)
        self.root = os.path.abspath(root)
        self.ops_per_s = ops_per_s
        self.seen = {} if include_existing else {p: m for m, p in find_ops(self.root)}
        self.current = None        # (path, started, phase_starts, emitted_phase)
        self.loop_existing = loop_existing

    def media_path(self, rel):
        """Map a studio URL path to a file, only ops.json under root (used by the server)."""
        p = os.path.abspath(os.path.join(self.root, rel))
        if not p.startswith(self.root + os.sep) or os.path.basename(p) != "ops.json":
            return None
        return p if os.path.isfile(p) else None

    def poll(self):
        if self.current:
            self.advance()
            return
        for m, p in find_ops(self.root):
            if self.seen.get(p) != m:
                self.seen[p] = m
                self.begin(p)
                return
        if self.loop_existing:
            self.seen = {}

    def begin(self, path):
        doc = json.load(open(path))
        ops = doc["ops"]
        rel = os.path.relpath(path, self.root)
        name = os.path.basename(os.path.dirname(path)) or "painting"
        phase_starts = {}
        for i, o in enumerate(ops):
            phase_starts.setdefault(o.get("phase", 0), i)
        st = doc.get("settings", {})
        kinds = {}
        for o in ops:
            kinds[o["kind"]] = kinds.get(o["kind"], 0) + 1
        started = time.time()
        dur = len(ops) / self.ops_per_s
        self.current = {"path": path, "rel": rel, "started": started, "phase_starts": phase_starts, "phase": -1,
                        "n": len(ops), "doc": doc, "name": name, "dur": dur}
        palette = sorted({(o.get("colour"), o["hex"]) for o in ops if "hex" in o and o.get("colour") is not None})
        panel = {"kind": "dreamforge", "ops_url": f"/media/dreamforge/{rel}", "n_ops": len(ops),
                 "width": doc["width"], "height": doc["height"], "phases": doc.get("phases", []),
                 "phase_starts": {str(k): v for k, v in phase_starts.items()}, "started_at": started,
                 "ops_per_s": self.ops_per_s, "palette": [h for _c, h in palette][:24], "counts": kinds,
                 "settings": {k: st.get(k) for k in ("colours", "complexity", "texture")}}
        self.hub.try_publish(E.make(
            "dreamforge", "painting_started",
            f"DreamForge painting “{name}”: {len(ops):,} operations, {st.get('colours', '?')} colours",
            f"dreamforge:{rel}", "start",
            {"panel": panel, "headline": {
                "kicker": "DREAMFORGE PLAYBACK", "title": f"Painting “{name}”",
                "subtitle": f"Oil Painter · {st.get('colours', '?')} colours · complexity {st.get('complexity', '?')}"
                            f" · {len(ops):,} brush operations",
                "progress": {"done": 0, "total": len(ops), "label": "operations replayed", "rate": self.ops_per_s,
                             "started_at": started}}}))

    def advance(self):
        c = self.current
        i = int((time.time() - c["started"]) * self.ops_per_s)
        phases = c["doc"].get("phases", [])
        for ph, start in sorted(c["phase_starts"].items()):
            if i >= start and ph > c["phase"]:
                c["phase"] = ph
                label = phases[ph] if ph < len(phases) else f"phase {ph}"
                self.hub.try_publish(E.make("dreamforge", "phase", f"Phase {ph + 1}/{len(phases)}: {label}",
                                            f"dreamforge:{c['rel']}#op{start}", "progress", {"phase": ph}))
        if i >= c["n"]:
            self.hub.try_publish(E.make("dreamforge", "painting_done",
                                        f"Painting “{c['name']}” complete: all {c['n']:,} operations replayed",
                                        f"dreamforge:{c['rel']}#op{c['n']}", "milestone", {}))
            self.current = None
