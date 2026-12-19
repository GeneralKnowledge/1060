import sys

import pytest

from research.compare_challengers import holm_losses, summarise


def test_holm_only_flags_significant_losses():
    per = {"a": (-100.0, 10.0), "b": (-5.0, 10.0), "c": (50.0, 10.0)}
    assert holm_losses(per) == ["a"]


def test_summary_pools_blocks_over_seeds():
    rows = {"t": [{"diff_bb_per_100": 10.0, "ci95": [0.2, 19.8]}, {"diff_bb_per_100": 30.0, "ci95": [20.2, 39.8]}]}
    s = summarise(rows)
    assert s["pooled"][0] == 20.0 and s["pooled"][1] > 10


def test_compare_refuses_heldout_seeds(monkeypatch):
    import research.compare_challengers as cc
    monkeypatch.setattr(sys, "argv", ["x", "--a", "mathematical", "--b", "mathematical", "--seeds", "500",
                                      "--decks", "1", "--out", "/tmp/x.json"])
    with pytest.raises(AssertionError):
        cc.main()


def test_abr_refuses_heldout_and_unflagged_confirm_seeds():
    from research.exploit_abr import evaluate
    for s in (450, 500, 999):
        with pytest.raises(AssertionError):
            evaluate("mathematical", "unused.npz", [s], 1)
