"""Parallel Compression Lab core: funnel, cohorts, held-out rules, resources, Hall of Fame."""

import json
import os
import sys
import types

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from pcl import lab as pcl  # noqa: E402


def pipeline(seeds_prelim=(1,), heldout_seeds=(900,)):
    p = types.SimpleNamespace()
    p.BUDGETS = [10, 20]

    def screen(lab, c, st, seed, wd):
        g = c["genome"]
        return {"bytes": g["b"], "err": g["e"]}

    def match(lab, c, st, seed, wd):
        assert (seed in heldout_seeds) == bool(st.get("heldout"))
        return {"bytes": c["genome"]["b"], "elo": -c["genome"]["e"], "seed": seed}

    p.STAGES = [
        {"name": "screen", "kind": "screen", "metric": "err", "keep": 2, "need": {"cpu": 1}},
        {"name": "prelim", "kind": "match", "metric": "elo", "higher": True, "keep": 1, "per_population": True,
         "need": {"cpu": 2}, "seeds": list(seeds_prelim)},
        {"name": "confirm", "kind": "match", "metric": "elo", "higher": True, "keep": 1, "per_population": True,
         "need": {"cpu": 1}, "seeds": list(heldout_seeds), "heldout": True},
    ]
    p.HANDLERS = {"screen": screen, "match": match}
    p.pool = lambda lab, st, c, parts: {"elo": sum(x["elo"] for x in parts) / len(parts), "n": len(parts)}
    return p


def test_funnel_per_budget_and_population(tmp_path):
    L = pcl.Lab(str(tmp_path / "lab.db"), pipeline())
    # budget 10: A has e=1,2,3 ; B has e=4 ; budget 20: A e=5 ; too big: e=0
    ids = {}
    for pop, b, e in [("A", 8, 1), ("A", 9, 2), ("A", 10, 3), ("B", 7, 4), ("A", 15, 5), ("A", 30, 0)]:
        ids[(pop, e)] = L.add_candidate(pop, {"b": b, "e": e})
    pcl.run(L, {"cpu": 3}, poll=0.01)
    st = {r["id"]: r for r in L.leaderboard()}
    # screen keeps 2 per budget across populations: e=1, e=2 in budget 10; e=3 and B's e=4 cut
    assert st[ids[("A", 3)]]["status"] == "eliminated"
    assert st[ids[("B", 4)]]["status"] == "eliminated"
    assert "larger than every budget" in st[ids[("A", 0)]]["note"]
    # prelim keeps 1 per (budget, population): e=1 champion of budget 10, e=5 of budget 20
    hof = {h["cand"] for h in L.hall_of_fame()}
    assert hof == {ids[("A", 1)], ids[("A", 5)]}
    ev = L.hall_of_fame()[0]["evidence"]
    assert set(ev["results"]) == {"screen", "prelim", "confirm"}
    assert any("Hall of Fame" in e["what"] for e in ev["events"])


def test_exploration_cannot_use_heldout_seeds(tmp_path):
    L = pcl.Lab(str(tmp_path / "lab.db"), pipeline(seeds_prelim=(900,)))
    cid = L.add_candidate("A", {"b": 5, "e": 1})
    with pytest.raises(RuntimeError, match="held-out seeds"):
        L.submit_stage(cid, L.p.STAGES[1])


def test_dataset_immutable_and_roles(tmp_path):
    L = pcl.Lab(str(tmp_path / "lab.db"), pipeline())
    f = tmp_path / "d.txt"
    f.write_text("x")
    L.register_dataset("d", str(f), "heldout")
    assert L.dataset("d", "heldout") == str(f)
    with pytest.raises(RuntimeError, match="role"):
        L.dataset("d", "search")
    f.write_text("y")
    with pytest.raises(RuntimeError, match="changed"):
        L.dataset("d")


def test_claim_respects_resources(tmp_path):
    L = pcl.Lab(str(tmp_path / "lab.db"), pipeline())
    cid = L.add_candidate("A", {"b": 5, "e": 1})
    L.x("update jobs set need=? where cand=?", json.dumps({"cpu": 1, "gpu": 1}), cid)
    assert L.claim("w", {"cpu": 4}) is None
    assert L.claim("w", {"cpu": 4, "gpu": 1})["cand"] == cid


def test_failed_job_marks_candidate(tmp_path):
    p = pipeline()
    p.HANDLERS["screen"] = lambda *a: 1 / 0
    L = pcl.Lab(str(tmp_path / "lab.db"), p)
    cid = L.add_candidate("A", {"b": 5, "e": 1})
    pcl.run(L, {"cpu": 1}, poll=0.01)
    assert L.cand(cid)["status"] == "failed"
    assert "ZeroDivisionError" in L.q1("select error from jobs where cand=?", cid)[0]
