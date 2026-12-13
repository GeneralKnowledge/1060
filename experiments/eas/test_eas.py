"""Checks for the EAS simulation: scheduler mechanics and the behaviours' basic contracts. python3 -m pytest -q"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from activity import Activity, ActivityManager, SocialJudge  # noqa: E402
from gpu_sim import GPU, Job  # noqa: E402
import random  # noqa: E402
import run_sim  # noqa: E402


def _drive(gpu, until=60.0):
    t = 0.0
    while t < until and gpu.has_work():
        dt = gpu.step(t, until=until)
        t += dt if dt > 0 else 0.01
    return t


def test_resident_state_skips_rebuild():
    g = GPU("eas")
    done = []
    g.submit(Job(0, "chan", 3000, 50, 4, done=lambda j, t: done.append(j)))
    _drive(g)
    g.submit(Job(1, "chan", 3050, 30, 4, done=lambda j, t: done.append(j)))
    _drive(g)
    assert done[0].rebuilt and not done[1].rebuilt
    assert g.stats["rebuild_tok"] == 3000


def test_background_paused_while_interactive_runs():
    g = GPU("eas")
    bg = Job(0, "res", 0, 100, 400, prio=4)
    g.submit(bg)
    t = 0.0
    for _ in range(20):
        t += g.step(t)
    gen0 = bg.gen
    fg = Job(t, "chan", 0, 200, 20, prio=0)
    g.submit(fg)
    while fg.t_done is None:
        t += g.step(t)
    assert bg.gen == gen0          # no background token while the interactive job was running
    assert g.stats["paused_passes"] > 0


def test_fifo_does_not_pause():
    g = GPU("fifo")
    bg = Job(0, "res", 0, 100, 400, prio=4)
    g.submit(bg)
    t = 0.0
    for _ in range(20):
        t += g.step(t)
    gen0 = bg.gen
    fg = Job(t, "chan", 0, 200, 20, prio=0)
    g.submit(fg)
    while fg.t_done is None:
        t += g.step(t)
    assert bg.gen > gen0


def test_background_does_not_evict_warm_conversation():
    g = GPU("eas", slots=2)
    for k in ("a", "b"):
        g.submit(Job(0, k, 0, 2000, 2, prio=0))
    t = _drive(g)
    r = Job(t, "res", 0, 100, 2, prio=4)
    g.submit(r)
    g.step(t)
    assert r.slot is None and set(g.slot_key) == {"a", "b"}


def test_cancel_drops_job():
    g = GPU("eas")
    flag = [False]
    j = Job(0, "x", 0, 10, 500, prio=3, cancel=lambda t: flag[0])
    g.submit(j)
    t = 0.0
    for _ in range(5):
        t += g.step(t)
    flag[0] = True
    g.step(t)
    assert not g.has_work() and g.stats["cancelled"] == 1


def test_activity_request_fields():
    a = Activity("research", "res:gpus", 0.0, 1200, 600)
    r = a.to_request(0.0)
    assert r["priority"] == "background" and r["pausable"] and r["class"] == "research"
    d = Activity("direct", "general", 0.0, 40, 100, deadline=30.0).to_request(0.0)
    assert d["priority"] == "interactive" and d["deadline_ms"] == 30000 and not d["pausable"]
    assert Activity("moderation", "c", 0, 1, 1, prio=0).prio == 0   # escalation overrides the class


def test_budget_refuses_unprompted_posts():
    class S:
        def submit(self, a, now): pass
        def busy_share(self, now): return 0.0
        def interactive_waiting(self): return False
    am = ActivityManager(S(), max_unprompted_per_hour=2)
    for i in range(2):
        a = Activity("participate", "c", i, 10, 10)
        assert am.propose(a, i)
        am.finished(a, i)
    assert not am.propose(Activity("participate", "c", 3, 10, 10), 3)


def test_judge_defers_in_flow_and_never_over_share():
    j = SocialJudge(random.Random(0))
    assert sum(j.decide("stuck", False, 1e9, 0.0)[0] for _ in range(2000)) > 800
    assert sum(j.decide("stuck", True, 1e9, 0.0)[0] for _ in range(2000)) < 300
    assert sum(j.decide("agenda", False, 1e9, 0.5)[0] for _ in range(500)) == 0


def test_behaviours_run_and_entity_is_quieter():
    rows = {n: run_sim.run(n, 1, 1.0, hours=2) for n in ("chatbot", "observer", "entity")}
    assert rows["chatbot"]["posts_per_100"] > 90
    assert rows["entity"]["posts_per_100"] < 10
    assert rows["entity"]["thoughts"] > rows["entity"]["thoughts_spoken"]
    assert rows["entity"]["direct_p50"] < rows["observer"]["direct_p50"]


def test_cancel_reason_is_returned():
    class S:
        def submit(self, a, now): pass
        def busy_share(self, now): return 0.0
        def interactive_waiting(self): return False
    am = ActivityManager(S())
    a = Activity("participate", "room", 0, 10, 10, cancel_if=lambda t: "answered_by_person" if t > 5 else None)
    assert am.check_cancel(a, 1) is None and am.check_cancel(a, 6) == "answered_by_person"
    b = Activity("consider", "room", 0, 10, 10, cancel_if=lambda t: True)
    assert am.check_cancel(b, 0) == "cancelled"


def test_cost_policy_lets_background_take_a_cheap_or_dead_state():
    g = GPU("eas", slots=2)
    g.submit(Job(0, "big", 0, 2000, 2, prio=0))
    g.submit(Job(0, "small", 0, 50, 2, prio=0))
    t = _drive(g)
    r = Job(t, "res", 0, 100, 2, prio=4)
    g.submit(r)
    g.step(t)
    assert g.slot_key[r.slot] == "res" and "big" in g.slot_key      # took the cheap one
    g2 = GPU("eas", slots=1)
    g2.submit(Job(0, "big", 0, 2000, 2, prio=0))
    t = _drive(g2)
    late = Job(t + 3600, "res", 0, 100, 2, prio=4)                   # an hour later the conversation is cold
    g2.submit(late)
    g2.step(t + 3600)
    assert late.slot == 0


def test_spill_keeps_background_progress():
    for spill, lost in ((False, True), (True, False)):
        g = GPU("eas", slots=1, spill=spill)
        bg = Job(0, "res", 0, 100, 300, prio=4)
        g.submit(bg)
        t = 0.0
        for _ in range(60):
            t += g.step(t)
        fg = Job(t, "chan", 0, 100, 10, prio=0)
        g.submit(fg)
        while bg.t_done is None:
            t += g.step(t)
        assert (g.stats["bg_lost_tok"] > 0) == lost


def test_compute_budget_is_separate_from_talk_budget():
    class S:
        def submit(self, a, now): pass
        def busy_share(self, now): return 0.0
        def interactive_waiting(self): return False
    am = ActivityManager(S(), compute_share=0.3, max_unprompted_per_hour=1)
    for i in range(6):                        # a minute of fully autonomous GPU use
        am.compute.observe(10 * i, 10_000.0 * i)
    assert not am.compute.allows()
    assert not am.propose(Activity("research", "res:x", 10, 1200, 600), 10)
    p = Activity("participate", "c", 10, 10, 10)
    assert am.propose(p, 10)                  # speaking is governed by the talk budget, not the compute budget
    am.finished(p, 10)
    assert not am.propose(Activity("participate", "c", 11, 10, 10), 11)
    assert am.propose(Activity("understand", "c", 11, 100, 8), 11)   # listening is in neither budget


def test_spill_all_restores_conversations_instead_of_rebuilding():
    rows = {sp: run_sim.run("entity", 1, 4.0, hours=2, channels=16, slots=4, spill=sp) for sp in (False, "all")}
    assert rows["all"]["rebuild_tok"] < rows[False]["rebuild_tok"] / 3
    assert rows["all"]["restored"] > 0


def test_review_fixes():
    # A: thinking yields to people
    c = Activity("consider", "room", 0, 10, 32)
    assert not c.interactive and c.pausable and c.to_request(0)["priority"] == "background"

    # C: a pending unprompted post holds its budget unit; a cancel releases it
    class S:
        def submit(self, a, now): pass
        def busy_share(self, now): return 0.0
        def interactive_waiting(self): return False
    am = ActivityManager(S(), max_unprompted_per_hour=1)
    p1 = Activity("participate", "c", 0, 10, 10)
    assert am.propose(p1, 0)
    assert not am.propose(Activity("participate", "c", 1, 10, 10), 1)     # reserved, not yet spent
    am.finished(p1, 2, cancelled=True)
    assert am.propose(Activity("participate", "c", 3, 10, 10), 3)          # released

    # request_id: one handle from the activity to serve.py's /v1/cancel
    a = Activity("research", "res:x", 0, 1200, 600)
    assert a.to_request(0)["request_id"] == a.request_id == f"req_eas_{a.id:04d}"


def test_background_never_displaces_a_warm_state_even_from_a_snapshot():
    # B: conversation "a" is resident in a busy slot; a background request on "a" must not take slot 1 holding "b"
    g = GPU("eas", slots=2)
    g.submit(Job(0, "b", 0, 2000, 2, prio=0))
    t = _drive(g)
    g.submit(Job(t, "a", 0, 50, 400, prio=0))
    t += g.step(t)
    bg = Job(t, "a", 0, 20, 5, prio=3)
    g.submit(bg)
    g.step(t)
    assert bg.slot is None and "b" in g.slot_key


def test_unrelated_message_does_not_answer_a_question():
    # D: only a reply to the question resolves it
    from community import Community
    w = Community(seed=3, hours=2)
    qs = [m for _, _, m in w.heap if m.kind == "question" and m.answered_by_human]
    assert qs and all(any(x.reply_to == q.id for _, _, x in w.heap) for q in qs)


class _Sched:
    def submit(self, a, now): pass
    def cancel(self, a, now=None): pass
    def busy_share(self, now): return 0.0
    def interactive_waiting(self): return False


def _contracts_dir():
    d = os.environ.get("EAS_CONTRACTS") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "contracts")
    return d if os.path.isdir(os.path.join(d, "schemas")) else None


def test_requests_and_records_conform_to_activity_contract():
    """activity/1.0 (PR 40 contracts): request metadata, chat body and the activity record. Uses the shared schemas
    when experiments/contracts (or $EAS_CONTRACTS) is present; the stdlib checks below run either way."""
    import re
    import time
    am = ActivityManager(_Sched(), random.Random(0))
    acts = [Activity(c, "discord:general", 0.0, 50, 64, deadline=(20.0 if c == "direct" else None))
            for c in ("direct", "participate", "mention", "consider", "moderation", "community", "understand",
                      "initiative", "consolidate", "research")]
    for a in acts:
        r = a.to_request(5.0)
        assert re.fullmatch(r"req_[A-Za-z0-9_-]{4,80}", r["request_id"])
        assert re.fullmatch(r"act_[A-Za-z0-9_-]{4,80}", r["activity_id"])
        assert isinstance(r["rank"], int) and 0 <= r["rank"] <= 9
        assert "cancel" not in r and not any(k.startswith("est_") for k in r) and "keep" not in r
    am.propose(acts[-1], 0.0)
    am.finished(acts[-1], 1.0, cancelled=True, reason="conversation_resumed")
    rec = acts[-1].to_record(created_ms=int(time.time() * 1000))
    assert rec["state"] == "cancelled" and rec["cancel_reason"] == "conversation_resumed"
    d = _contracts_dir()
    if d is None:
        return
    sys.path.insert(0, d)
    from validator import Schemas
    S = Schemas(os.path.join(d, "schemas"))
    for a in acts:
        body = dict(a.to_request(5.0), **a.body_extras(), model="bonsai", max_tokens=a.max_tokens,
                    messages=[{"role": "user", "content": "x"}])
        assert S.errors("activity.schema.json#/$defs/request_metadata", a.to_request(5.0)) == []
        assert S.errors("activity.schema.json#/$defs/chat_request_body", body) == []
        assert S.errors("activity.schema.json#/$defs/activity", a.to_record(created_ms=1)) == [], a.cls
    assert S.errors("activity.schema.json#/$defs/activity", rec) == []


def test_trace_sim_runs_a_fresh_prompt_trace():
    import trace_sim
    rows = [dict(t=float(i * 5), conversation=f"r{i % 3}", cls=c, priority=p, rank=k, deadline_ms=d, pausable=bg,
                 ctx=190, new=250, max_tokens=80, out=40, fresh=True)
            for i, (c, p, k, d, bg) in enumerate([("direct", "interactive", 0, 180000, False),
                                                  ("research", "background", 4, None, True),
                                                  ("community", "interactive", 1, None, False)] * 4)]
    for mode in ("fifo", "eas"):
        r = trace_sim.simulate(rows, mode)
        assert r["unfinished"] == 0 and r["direct"]["deadline_met_pct"] == 100.0
        assert r["interactive"]["n"] == 8 and r["background"]["n"] == 4


def test_starvation_bound_lets_background_through():
    # every slot holds a warm state: without the bound background waits; with it, it runs after bg_max_wait
    def run(bound):
        g = GPU(mode="eas", slots=1, bg_max_wait=bound)
        warm = Job(0.0, "conv", 0, 2000, 5, prio=0, pausable=False)
        g.submit(warm)
        t = 0.0
        for _ in range(4):      # keep the conversation alive: it comes back every 20 s
            t = _drive_from(g, t, t + 20)
            g.submit(Job(t, "conv", 2000, 30, 5, prio=0, pausable=False))
        t = _drive_from(g, t, t + 5)
        bg = Job(t, "research", 0, 100, 5, prio=4, kind="research", keep=False)
        g.submit(bg)
        _drive_from(g, t, t + 90)
        return bg.t_first
    assert run(None) is None
    assert run(60.0) is not None


def _drive_from(gpu, t, until):
    while t < until:
        nt = min(until, gpu.next_wake(t) or until)
        dt = gpu.step(t, until=nt)
        t += dt if dt > 0 else nt - t
    return t


def test_resident_trace_from_the_shared_chat_day_loop():
    """Needs experiments/sharedchat (PR 37) or $SHAREDCHAT; skipped otherwise."""
    import subprocess
    import tempfile
    sc = os.environ.get("SHAREDCHAT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sharedchat")
    if not os.path.isdir(os.path.join(sc, "sharedchat")):
        return
    with tempfile.TemporaryDirectory() as d:
        out = os.path.join(d, "t.jsonl")
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "resident_trace.py"),
                        "--sharedchat", sc, "--residents", "2", "--days", "2", "--out", out], check=True,
                       capture_output=True)
        import json
        rows = [json.loads(x) for x in open(out)]
    assert rows and {r["conversation"] for r in rows} == {"r0", "r1"}
    assert all(isinstance(r["rank"], int) and r["fresh"] and r["ctx"] > 0 for r in rows)
    assert {"direct", "research"} <= {r["cls"] for r in rows}
