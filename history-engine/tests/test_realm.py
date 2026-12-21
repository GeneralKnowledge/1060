"""Realm prototype: unified person, holdings-based options, institutions, orders (history_engine.realm).

The two acceptance tests named first in review: the same person under different holdings (ladder) and
competing rights over the same grain. Then the invariants: one inventory per resource, no magical
authority, no universal recognition, no occupation gates, no office immortality, no unexplained options,
causal persistence, deterministic replay.
"""

import pytest

from history_engine.realm import experiments as X
from history_engine.realm.world import Realm


@pytest.fixture(scope="module")
def run1():
    return Realm(seed=1, weather=X.DEARTH).run()


@pytest.fixture(scope="module")
def ladder():
    return X.ladder(seeds=range(1, 4))


# ------------------------------------------------------------------ acceptance 1: the same person

def test_ladder_branches_start_from_the_same_world(ladder):
    assert ladder["paired_start_identical"]


def test_ladder_holdings_change_options_relevantly(ladder):
    s = ladder["summary"]
    office_only = {"report_true", "report_less", "refer_up", "remit_this", "let_be", "hold_to_custom", "wait_and_see"}
    # a plot adds what a plot makes possible and binds the holder to the manor's demands
    assert s["B"]["orders_received"] > s["A"]["orders_received"]
    assert s["B"]["n_options"] > s["A"]["n_options"]
    # a grain store opens what grain makes possible, never an office's choices
    assert {"sell_grain", "keep"} & set(s["C"]["options_gained_vs_A"])
    assert not office_only & set(s["C"]["options_gained_vs_A"])
    # an office opens the office's choices: issuing orders, reporting, dealing with refusals
    assert office_only & set(s["D"]["options_gained_vs_A"])
    assert s["D"]["orders_issued"] > 0 and s["A"]["orders_issued"] == 0


def test_losing_the_plot_removes_options_and_names_why():
    r = X.ladder_run(1, "E")
    w_after = [c for c, n in r["could_not"] if c.startswith(("sell_land", "petition_lord"))]
    assert w_after, "after losing the plot the could-not list names land or manor membership"


def test_ladder_chains_have_ledger_ids(ladder):
    for c in ("B", "C", "D"):
        ex = [x for run in ladder["runs"][c] for x in run["chains"]["examples"]]
        assert ex, c
        for x in ex:
            assert x["decision"].startswith("reg:") and x["requires"] and x["world_change"]
            assert all(i.startswith("reg:") for i, _, _ in x["world_change"])


# ------------------------------------------------------------------ acceptance 2: competing rights

def test_competing_rights_paid_once_and_not_automatic():
    r = X.competing(seeds=range(1, 4))
    assert r["rows"]
    assert r["all_recorded"] and r["never_paid_twice"] and r["conserved"] and r["not_automatic"]
    kinds = {k.split(":")[0] for k in r["outcomes"]}
    assert kinds == {"render", "collect", "fine"}


def test_identical_holdings_different_beliefs_different_decisions():
    r = X.beliefs(seeds=range(1, 4))
    assert r["pairs"] > 0 and r["different_decision"] > 0


def test_removing_a_holding_names_the_missing_requirement():
    r = X.forced()
    for kind, v in r.items():
        assert v["lost_total"] > 0, kind
        assert v["lost_with_reason_named"] == v["lost_total"], kind


# ------------------------------------------------------------------ invariants

def test_region_invariants_hold(run1):
    assert run1.run_.violations == []


def test_deterministic_replay(run1):
    assert Realm(seed=1, weather=X.DEARTH).run().region.digest() == run1.region.digest()


def test_no_occupation_gates():
    w = Realm(seed=2, weather=X.DEARTH)
    for i, p in enumerate(sorted(w.persons.values(), key=lambda q: q.id)):
        p.occupation = ["smith", "priest", "miller", "", "lord"][i % 5]
    assert w.run().region.digest() == Realm(seed=2, weather=X.DEARTH).run().region.digest()


def test_one_inventory_per_resource(run1):
    """Grain and goods: one asset per inventory. Land: parcels, which reconcile exactly with the Economy."""
    assert run1.reconcile() == []
    seen = {}
    for a in run1.assets.values():
        if a.kind == "land":
            continue
        key = (a.kind, a.inventory)
        assert key not in seen, f"{a.id} and {seen[key]} share {key}"
        seen[key] = a.id


def test_no_magical_authority(run1):
    led = {r["id"]: r for r in run1.region.ledger}
    answered = {c for r in run1.region.ledger if r["kind"] == "decision" and r.get("situation") == "order" for c in r["causes"]}
    orders = [r for r in run1.region.ledger if r["kind"] == "order"]
    assert orders
    for r in orders:
        assert r.get("actor") and r.get("right") and r.get("target"), r
        assert r["id"] in answered or r["id"] in {o.record for o in run1.orders if o.status == "void"}, \
            f"order {r['id']} was never decided by its receiver"
    assert led


def test_no_universal_recognition(run1):
    ex = run1.exercised()
    spreads = [v["recognised_spread"] for v in ex.values() if v["recognised_spread"] is not None]
    assert spreads and all(s > 0 for s in spreads)


def test_no_office_immortality():
    w = Realm(seed=3)
    man = next(e for e in w.entities.values() if e.kind == "manor")
    reeve = w.holder(man.id, "reeve")
    reeve.health = 0.0                      # dies in the first month
    w.run()
    assert reeve.id not in w.region.people
    off = man.offices["reeve"]
    assert off.holder != reeve.id
    assert any(d.to_office == off.id for d in w.delegations.values()), "the delegation stays with the office"


def test_no_unexplained_options(run1):
    for r in run1.region.ledger:
        if r["kind"] == "decision":
            for c in r.get("could_not") or []:
                assert c["code"].startswith("missing:") and c["why"], c


def test_causal_persistence(run1):
    """Every record names its causes, and an eviction is remembered by the evicted."""
    for r in run1.region.ledger:
        assert r["causes"], r
    ev = [r for r in run1.region.ledger if r["kind"] == "possession_changed" and "put off" in r["text"]]
    for r in ev:
        hid = r["src"]
        people = [p for p in run1.persons.values() if p.household == hid]
        assert any(m.record == r["id"] for p in people for m in p.memories)


# ------------------------------------------------------------------ assets reconcile with the Economy

def test_asset_reconciliation_through_every_kind_of_transfer():
    """Sales, evictions, grants, escheats, households leaving, inheritance and the ladder's gain/loss/regain:
    after every month the parcels and the Economy agree (checked by the run's audit)."""
    kinds = set()
    for var in ({}, {"no_manor": True}):
        for s in range(1, 6):
            w = Realm(seed=s, weather=X.DEARTH, variant=var).run()
            assert [v for v in w.run_.violations if v["invariant"] == "assets"] == [], (var, s)
            for r in w.region.ledger:
                if r["kind"] in ("possession_changed", "ownership_changed"):
                    t = r["text"]
                    kinds.add("sold" if " sells " in t else "evicted" if "put off" in t else "granted" if " grants " in t
                              else "escheat" if "escheat" in t else "left" if "left behind" in t
                              else "inherited" if "inherits" in t else "other")
    for c in ("E", "F"):
        assert X.ladder_run(1, c)["violations"] == 0
    assert {"sold", "evicted", "inherited", "left"} <= kinds, kinds


def test_reconcile_catches_drift():
    w = Realm(seed=1)
    assert w.reconcile() == []
    h = next(h for s in w.eco.settlements.values() for h in s.households if h.land_acres > 0)
    h.land_acres += 3                                   # the Economy changes behind the assets' back
    assert any(v.get("inventory") == h.id for v in w.reconcile())
    h.land_acres -= 3
    a = w.parcels(h.id)[0]
    a.possessor = "someone else"                        # an asset record changes behind the Economy's back
    assert any(v.get("asset") == a.id for v in w.reconcile())
