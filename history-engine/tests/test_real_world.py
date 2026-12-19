"""Gates on the real Europe 1000-1499 world. Skipped until `python -m history_engine build` has run."""

import json
import pathlib
import random

import pytest

from history_engine.anchors import build_anchors
from history_engine.engine import Intervention, compare, run

WORLD = pathlib.Path(__file__).resolve().parents[1] / "build" / "world.json"
pytestmark = pytest.mark.skipif(not WORLD.exists(), reason="no build/world.json")


@pytest.fixture(scope="module")
def loaded():
    w = json.loads(WORLD.read_text())
    anchors, _ = build_anchors(w)
    return w, anchors, run(anchors, w)


def test_untouched_replay_reproduces_the_record(loaded):
    _, anchors, base = loaded
    assert base.released == {}
    assert len(base.fired) == len(anchors)


def test_random_single_changes_stay_traceable(loaded):
    w, anchors, base = loaded
    rng = random.Random(1)
    recorded = {e["id"]: e for e in base.chronicle}
    reigns = [a for a in anchors if a.kind == "reign_start"]
    for k in range(150):
        if k % 3 == 0:
            a = rng.choice(anchors)
            iv = Intervention("1", a.year, "block", a.id)
        elif k % 3 == 1:
            iv = Intervention("1", rng.randint(1000, 1499), "end_polity", rng.choice(sorted(w["polities"])))
        else:
            a = rng.choice(reigns)
            iv = Intervention("1", a.year + rng.randint(0, 5), "end_reign", a.id)
        alt = run(anchors, w, [iv])
        if alt.never_applied:
            assert alt.chronicle == base.chronicle
            continue
        assert compare(base, alt)["untraced_releases"] == []
        assert ([e for e in base.chronicle if e["year"] < iv.year]
                == [e for e in alt.chronicle if e["year"] < iv.year])
        assert all(recorded[e["id"]] == e for e in alt.chronicle if e["status"] == "recorded")
