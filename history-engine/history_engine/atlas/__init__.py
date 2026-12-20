"""Living atlas: the world data a renderer draws, generated from a realm run (layout) and exported from it.

The simulation owns what exists and what happened; the layout generator owns starting geography and positions,
which become world data; the renderer only decides how things look. Every object carries two labels:
`provenance` (simulated / world-generated / real-world evidence / renderer-only) and `coverage` (fully causal /
partially causal / visual-only / not yet implemented). See docs/atlas.md.
"""
from .layout import generate, PROVENANCE, COVERAGE

__all__ = ["generate", "PROVENANCE", "COVERAGE"]
