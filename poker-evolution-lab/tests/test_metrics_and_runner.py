from tournaments.runner import paired_diff, run_match


def test_runner_conserves_and_pairs():
    lineup = ["random", "station", "tight", "aggressive", "balanced", "random"]
    a = run_match(lineup, 12, seed=5, workers=3, chunk=4)
    b = run_match(lineup, 12, seed=5, workers=1, chunk=4)
    assert a["hands"] == 72
    assert abs(sum(x["bb_per_100"] for x in a["agents"])) < 1e-6
    # Same seed, lineup and session length: identical results whatever the worker count.
    assert [x["bb_per_100"] for x in a["agents"]] == [x["bb_per_100"] for x in b["agents"]]
    d = paired_diff(a, b, 0)
    assert d["diff_bb_per_100"] == 0
    for x in a["agents"]:
        assert 0 <= x["wtsd"] <= 1 and 0 <= x["vpip"] <= 1
