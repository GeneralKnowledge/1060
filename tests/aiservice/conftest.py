import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fake_server import FakeServer


@pytest.fixture
def fake():
    s = FakeServer()
    yield s
    s.close()


INTEGRATION = ("test_adapters.py", "test_serve_py.py")


def pytest_terminal_summary(terminalreporter):
    """Always say how much consumer integration coverage actually ran, so a skip can't pass unnoticed."""
    counts = {}
    for outcome in ("passed", "failed", "skipped", "error"):
        n = sum(1 for r in terminalreporter.stats.get(outcome, [])
                if any(f in getattr(r, "nodeid", "") or f in str(getattr(r, "location", ("",))[0]) for f in INTEGRATION))
        if n:
            counts[outcome] = n
    if counts:
        terminalreporter.write_line("aiservice consumer integration (pinned in tests/aiservice/consumers.json): "
                                    + ", ".join(f"{n} {k}" for k, n in counts.items())
                                    + ("" if not counts.get("skipped") else
                                       "  <- NOT ALL RAN: python3 tests/aiservice/consumers.py --fetch"))
