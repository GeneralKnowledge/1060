"""Training must never need a display or a Windows-only module."""

import re

from mel.config import LAB_ROOT

FORBIDDEN = [r"\bwin32api\b", r"\bimshow\b", r"\bnamedWindow\b", r"SimpleImageViewer", r"render_mode=\"human\"",
             r"\.render\("]


def test_no_gui_or_windows_dependencies_in_lab_code():
    for path in (LAB_ROOT / "mel").rglob("*.py"):
        text = path.read_text()
        for pattern in FORBIDDEN:
            assert not re.search(pattern, text), f"{path.name} matches {pattern}"
