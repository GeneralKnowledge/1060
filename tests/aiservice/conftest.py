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
