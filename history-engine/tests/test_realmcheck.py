"""realmcheck judges the realm prototype's results; these tests need no realm package."""
from collections import Counter

from history_engine.people import realmcheck as rc


def _probe(t_reads=None, calls=10, recorded=8, outside=2):
    p = rc.Probe()
    p.mind_calls, p.recorded, p.outside = calls, recorded, outside
    p.t_reads = Counter(t_reads or {})
    return p


def _rows(res, probe=None):
    return {r["feature"]: r for r in rc.judge(res, probe)}


def test_secret_read_fails_and_cannot_be_allowed():
    secret = next(iter(rc.SECRET)) if isinstance(rc.SECRET, (set, tuple, list)) else rc.SECRET
    rows = _rows({}, _probe({secret + "x": 1}))
    assert rows["realm:truth_blind"]["status"] == "FAIL"
    assert "realm:truth_blind" in rc.NEVER_ALLOW and "realm:decision_process" in rc.NEVER_ALLOW


def test_private_store_read_warns():
    assert _rows({}, _probe({"grain": 3}))["realm:truth_blind"]["status"] == "WARN"


def test_decision_outside_mind_decide_fails():
    assert _rows({}, _probe(calls=5, recorded=8, outside=0))["realm:decision_process"]["status"] == "FAIL"


def test_silent_rank_fails():
    br = {"lord": {"people": 1, "opportunities": 40, "situation_kinds": 6},
          "follower": {"people": 4, "opportunities": 0, "situation_kinds": 0}}
    assert _rows({"by_rank": br})["realm:non_heads_decide"]["status"] == "FAIL"


def test_holding_judged_per_seed_not_pooled():
    # pooled, A already had petition_lord in one seed; per seed B gains it in 2 of 3
    runs = {"A": [{"options": ["beg"]}, {"options": ["beg", "petition_lord"]}, {"options": ["beg"]}],
            "B": [{"options": ["beg", "petition_lord"], "could_not": []}] * 3}
    summ = {"A": {"hunger_months": 10, "died": 1, "alive": 2},
            "B": {"what": "plot", "options_gained_vs_A": [], "hunger_months": 4, "died": 0, "alive": 3}}
    rows = _rows({"ladder": {"summary": summ, "runs": runs, "seeds": [1, 2, 3], "paired_start_identical": True}})
    assert rows["realm:holding_adds_options:B"]["status"] == "PASS"
    assert rows["realm:holding_changes_life:B"]["status"] == "PASS"


def test_collective_stages_need_real_effects():
    ds = [{"peak": 1, "league_acts": [], "outcome": "broken by the captain", "informer": "x", "informer_was": "organiser"}] * 8
    ds += [{"peak": 3, "league_acts": ["conceal_together"], "outcome": "the captain conceded", "better_off": True}] * 2
    rows = {r["feature"]: r["status"] for r in rc.judge_collective({"dossiers": {"A": ds}})}
    assert rows["collective:organisation:A"] == "WARN"          # 2 of 10 got a second member
    assert rows["collective:information_security:A"] == "WARN"  # captain heard of 8 of 10
    assert rows["collective:enforcement:A"] == "PASS"           # 2 wins in 10
    assert rows["collective:collective_action:A"] == "WARN"     # too few leagues to compare
    assert rows["collective:durable_power:A"] == "WARN"         # no paired comparison
