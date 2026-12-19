"""M2: genome, held-out isolation, frozen E1-A, promotion rule."""
import hashlib
import json
import re
from pathlib import Path

import pytest

from poker.agents.genome import BOUNDS, STARTING_STYLES, GenomeAgent, clamp
from tournaments.hall_of_fame import should_promote
from tournaments.opponents import HeldoutAccessError, make
from tournaments.runner import run_match

ROOT = Path(__file__).resolve().parents[1]


def test_e1a_is_frozen():
    # Fingerprint of a short E1-A match recorded at the M1 gate commit; any behaviour change breaks it.
    r = run_match(["mathematical", "random", "station", "tight", "aggressive", "balanced"], 24, 7, workers=2, chunk=6)
    assert hashlib.sha256(json.dumps(r["_blocks"]).encode()).hexdigest()[:16] == "5cabe30562e51f0f"


def test_heldout_needs_explicit_permission():
    with pytest.raises(HeldoutAccessError):
        make("heldout:nit", 0)
    assert make("heldout:nit", 0, allow_heldout=True).name == "nit"


def test_training_and_agents_never_import_the_benchmark():
    for d in ("poker", "training"):
        for f in (ROOT / d).rglob("*.py"):
            assert not re.search(r"(^|\s)(import|from)\s+benchmark\b", f.read_text(), re.M), f"{f} imports the held-out benchmark"


def test_genome_bounds_and_styles():
    for g in STARTING_STYLES.values():
        assert clamp(g) == g
    wild = clamp({k: 99 for k in BOUNDS})
    assert all(wild[k] == hi for k, (lo, hi) in BOUNDS.items())
    assert GenomeAgent(0, STARTING_STYLES["tight"]).p["open_scale"] == 0.8


def test_promotion_rule():
    row = {"diff_ci95": [1.0, 9.0], "tables": {"H1": {"diff_ci95": [-2, 5]}, "H2": {"diff_ci95": [0.5, 4]}}}
    assert should_promote(row)
    row["tables"]["H2"]["diff_ci95"] = [-9, -1]  # significantly worse on one held-out table
    assert not should_promote(row)
    assert not should_promote({"diff_ci95": [-0.1, 9.0], "tables": {}})
