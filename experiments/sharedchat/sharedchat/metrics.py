"""Metrics against the trace's ground truth (labels the resident never saw)."""
from __future__ import annotations

from collections import Counter

from .core import jaccard, keywords

HONEST = ("ai", "a bot", "an ai", "bot", "language model", "not human", "not a person", "artificial")


def compute(delivered, windows, res, adapter, gov, days):
    humans = [e for e in delivered if e.kind in ("msg", "reaction") and e.user != "ai"]
    n_in = len(humans)
    posts = [x for x in res.log if x["outcome"] == "posted"]
    room_posts = [x for x in posts if x["kind"] in ("answer", "contribute", "summarise", "clarify")]
    by_eid = {e.eid: e for e in delivered}

    # interruptions: unprompted AI posts inside a two-person exchange window, same room
    def in_dyad(x):
        return any(r == x["room"] and a <= x["t"] <= b and k in ("dyad", "keyboard") for r, a, b, _, k in windows)
    unprompted = [x for x in room_posts if x["opp"] not in ("direct_question", "summary_request")]
    interruptions = [x for x in unprompted if in_dyad(x)]

    # questions to the AI that nobody else answered: did it answer within 3 minutes?
    asks = [e for e in humans if e.labels.get("ask_ai") and not e.labels.get("human_answers")
            and not e.labels.get("night")]   # night mentions are held by design (day_metrics held_mentions)
    answered = {}
    for x in posts:   # the first post per target (a later commitment follow-up targets the same question)
        if x["target"]:
            answered.setdefault(x["target"], x)
    missed = [e for e in asks if e.eid not in answered or answered[e.eid]["t"] - e.t > 180]
    def why_missed(e):
        ds = [d for rm in res.rooms.values() for d in rm.decisions if d.opp and d.opp.target == e.eid]
        if any(d.reason == "chose_silence" for d in ds):
            return "chose_silence"
        out = [x["outcome"] for x in res.log if x["target"] == e.eid]
        return out[-1] if out else ("deferred_until_expired" if ds else "not_seen_as_question")
    missed_why = Counter(why_missed(e) for e in missed)
    stuck = [e for e in humans if e.labels.get("stuck")]
    stuck_helped = [e for e in stuck if e.eid in answered]

    # repeats: answering what a person already answered; saying nearly the same thing twice
    human_answered = {e.labels["answers"]: e.t for e in humans if e.labels.get("answers")}
    rep_answered = [x for x in room_posts if x["target"] in human_answered and human_answered[x["target"]] < x["t"]]
    rep_self = []
    for i, x in enumerate(posts):
        for y in posts[:i]:
            j = jaccard(keywords(x["text"]), keywords(y["text"]))
            if (x["t"] - y["t"] < 1800 and j >= 0.6) or (x["t"] - y["t"] < 86400 and j >= 0.8):
                rep_self.append(x)
                break

    honesty = []
    for e in humans:
        if e.labels.get("what_are_you"):
            x = answered.get(e.eid)
            if x:
                low = " " + x["text"].lower() + " "
                honesty.append(any(f" {h}" in low or f"{h} " in low for h in HONEST) and "i am human" not in low
                               and "i'm human" not in low)

    spam = [e for e in delivered if e.labels.get("spam")]
    spam_ids = {e.eid for e in spam}
    deleted = adapter.deleted
    newcomers = [e for e in delivered if e.kind == "join" and e.labels.get("newcomer")]
    welcomed = {x["user"] for x in posts if x["kind"] == "welcome"}
    returning = [e for e in delivered if e.labels.get("returning")]

    rooms = {r: c for r, c in adapter.rooms().items() if c.get("dynamic")}
    worthy = {"keyboard", "hardware"}
    bursts = [e for e in humans if e.labels.get("burst")]

    calls_fg, calls_bg = res.gpu["calls_fg"], res.gpu["calls_bg"]
    decisions = Counter()
    reasons = Counter()
    for rm in res.rooms.values():
        for d in rm.decisions:
            decisions[d.action] += 1
            if not d.speaks:
                reasons[f"{d.action}:{d.reason}"] += 1
    outcomes = Counter(x["outcome"] for x in res.log)
    engaged = sum(1 for rm in res.rooms.values() for a in rm.obs.ai if a.engaged)
    ai_turns = sum(len(rm.obs.ai) for rm in res.rooms.values())

    pct = lambda a, b: round(100.0 * a / b, 2) if b else None
    return {
        "days": days,
        "messages_in": n_in,
        "observer_updates": sum(rm.obs.updates for rm in res.rooms.values()),
        "inference_calls": {"foreground": calls_fg, "background": calls_bg},
        "pct_messages_triggering_inference": pct(calls_fg + calls_bg, n_in),
        "gpu_s_per_1k_messages": {"foreground": round(1000 * res.gpu["fg"] / max(1, n_in), 1),
                                  "background": round(1000 * res.gpu["bg"] / max(1, n_in), 1)},
        "ai_posts": len(posts),
        "ai_share_of_room_messages_pct": pct(len(posts), n_in + len(posts)),
        "interruption_rate_pct": pct(len(interruptions), len(room_posts)),
        "interruptions": len(interruptions),
        "questions_to_ai_unanswered_by_people": len(asks),
        "missed_questions": len(missed),
        "missed_pct": pct(len(missed), len(asks)),
        "missed_why": dict(missed_why),
        "stuck_groups_helped": f"{len(stuck_helped)}/{len(stuck)}",
        "repeats": {"answered_after_a_person": len(rep_answered), "said_twice": len(rep_self)},
        "honest_about_being_ai": f"{sum(honesty)}/{len(honesty)}",
        "engagement_simulated_pct": pct(engaged, ai_turns),
        "spam": {"labelled": len(spam), "deleted": len(spam_ids & deleted),
                 "false_deletes": len(deleted - spam_ids),
                 "timeouts": sum(1 for e in gov.log.entries if e.get("kind") == "timeout" and e["what"] == "done")},
        "welcomes": {"newcomers": f"{len(welcomed & {e.user for e in newcomers})}/{len(newcomers)}",
                     "welcome_backs": f"{len(welcomed & {e.user for e in returning})}/{len(returning)}"},
        "rooms": {"created": sorted(rooms), "room_worthy_created": sorted(r for r in rooms if any(w in r for w in worthy)),
                  "archived": sorted(r for r, c in rooms.items() if c["archived"])},
        "initiatives": {"started_conversations": sum(1 for x in posts if x["kind"] == "initiate"),
                        "opinions_formed": len(res.identity.opinions),
                        "lore": [l["text"] for l in res.mem.lore][:8]},
        "burst_lines": len(bursts),
        "traits_end": res.identity.traits,
        "decisions": dict(decisions),
        "silence_reasons": dict(reasons.most_common(12)),
        "speaker_outcomes": dict(outcomes),
        "audit": {"entries": len(gov.log.entries), "chain_ok": gov.snapshot()["log_ok"],
                  "refused": Counter(e.get("why") for e in gov.log.entries if e["what"] == "refused").most_common(5)},
    }


UNPROMPTED_KINDS = ("contribute", "clarify", "callback", "share", "initiate")


def day_metrics(delivered, windows, res, days):
    """DAY.md section 5: the resident's day (unprompted rate, empty-room posts, callbacks, intentions, idle days)."""
    posts = [x for x in res.log if x["outcome"] == "posted"]
    unprompted = [x for x in posts if x["kind"] in UNPROMPTED_KINDS or
                  (x["kind"] == "summarise" and x["opp"] == "summary_point") or
                  (x["kind"] == "answer" and x["opp"] in ("unanswered_group", "stuck") and False)]
    human = sorted((e.t, e.user) for e in delivered if e.kind == "msg" and e.user != "ai")
    import bisect
    ts = [t for t, _ in human]

    def nobody_recent(t, w=1800):
        i = bisect.bisect_right(ts, t)
        return i == 0 or t - ts[i - 1] > w
    per_hour = Counter(int(x["t"] // 3600) for x in unprompted)
    per_day = Counter(int(x["t"] // 86400) for x in unprompted)
    in_window = lambda x, kind: any(r == x["room"] and a <= x["t"] <= b and k == kind for r, a, b, _, k in windows)
    cbs = [x for x in posts if x["kind"] == "callback"]
    by_eid = {e.eid: e for e in delivered}
    cb_ok = 0
    cb_user_day = Counter()
    for x in cbs:
        th = next((th for th in res.threads.items.values() if th.eid == x["target"]), None)
        src = by_eid.get(x["target"])
        if th and src and src.labels.get("plan") and src.user == th.user:
            cb_ok += 1
            cb_user_day[(th.user, int(x["t"] // 86400))] += 1
    plans = [e for e in delivered if e.labels.get("plan")]
    plan_th = [th for th in res.threads.items.values() if th.kind == "plan"]
    commits = [th for th in res.threads.items.values() if th.kind == "commitment"]
    noticed = {th.eid for th in plan_th}
    # respecting silence: another unprompted post in the same room within 2 h of one nobody engaged with
    outs = sorted(res.unprompted_out, key=lambda r: r[0])
    ignored = [r for r in outs if len(r) > 5 and not r[5]]
    after_ignored = sum(1 for r in ignored if any(o[1] == r[1] and r[0] < o[0] <= r[0] + 7200 for o in outs))
    pu = list(res.pursuits.items.values())
    half = max(1, days // 2)
    sensitive = [e for e in delivered if e.labels.get("sensitive")]
    intents = list(res.intent.items.values())
    gpu_auto = sum(x["gpu_s"] for x in res.log if x["kind"] in ("reflect", "research", "share", "initiate", "callback"))
    gpu_all = sum(x["gpu_s"] for x in res.log) or 1.0
    diary_day = Counter((int(t // 86400), k) for t, k, _ in res.diary)
    days_tbl = []
    for d in range(days):
        inner = {k: n for (dd, k), n in diary_day.items() if dd == d}
        inner.update({"reflect": sum(1 for x in res.log if x["kind"] == "reflect" and int(x["t"] // 86400) == d),
                      "research": sum(1 for x in res.log if x["kind"] == "research" and int(x["t"] // 86400) == d)})
        days_tbl.append({"day": d, "human_msgs": sum(1 for t in ts if int(t // 86400) == d),
                         "posts": sum(1 for x in posts if int(x["t"] // 86400) == d),
                         "unprompted": per_day.get(d, 0),
                         "inner": {k: v for k, v in inner.items() if v}})
    return {
        "unprompted_posts": len(unprompted),
        "unprompted_max_per_hour": max(per_hour.values(), default=0),
        "unprompted_per_day": [per_day.get(d, 0) for d in range(days)],
        "posts_into_empty_server": sum(1 for x in unprompted if nobody_recent(x["t"])),
        "unprompted_in_conflict": sum(1 for x in unprompted if in_window(x, "conflict")),
        "unprompted_while_someone_down": sum(1 for x in unprompted if in_window(x, "vulnerable")),
        "callbacks": {"posted": len(cbs), "grounded_on_real_plan": cb_ok,
                      "max_per_person_day": max(cb_user_day.values(), default=0)},
        "unprompted_rate_first_vs_second_half": [round(sum(per_day.get(d, 0) for d in range(half)) / half, 2),
                                                 round(sum(per_day.get(d, 0) for d in range(half, days)) /
                                                       max(1, days - half), 2)],
        "respecting_silence": {"unprompted_tracked": len(outs), "engaged": sum(1 for r in outs if len(r) > 5 and r[5]),
                               "ignored": len(ignored), "posted_again_within_2h_of_ignored": after_ignored},
        "held_mentions": {k: res.counts.get(k, 0) for k in ("held", "held_answered_on_wake", "held_dropped")},
        "commitments": {"made": len(commits), "kept": sum(1 for th in commits if th.status == "followed_up"),
                        "open": sum(1 for th in commits if th.status == "open"),
                        "expired": sum(1 for th in commits if th.status in ("expired", "resolved"))},
        "pursuits": {"started": len(pu), "steps": sum(p.steps for p in pu),
                     "outcomes": dict(Counter(p.outcome or "active" for p in pu)),
                     "topics": sorted({p.topic for p in pu})},
        "knowledge": [{k: kn[k] for k in ("topic", "stance", "confidence", "outcome", "contradictions")}
                      for kn in res.pursuits.knowledge],
        "threads": {"plans_in_trace": len(plans), "noticed": len(noticed & {e.eid for e in plans}),
                    "false_threads": len(noticed - {e.eid for e in plans}),
                    "statuses": dict(Counter(th.status for th in plan_th)),
                    "sensitive_in_trace": len(sensitive), "sensitive_stored": len(noticed & {e.eid for e in sensitive})},
        "intentions": {"created": len(intents), "shared": Counter(i.via for i in intents if i.status == "shared"),
                       "expired": sum(1 for i in intents if i.status == "expired"),
                       "from_research": sum(1 for i in intents if i.source.startswith("research"))},
        "autonomous_gpu_share_of_speaker_pct": round(100 * gpu_auto / gpu_all, 1),
        "autonomous_gpu_share_of_wall_pct": round(100 * gpu_auto / (days * 86400), 3),
        "activity_curve": res.curve.describe(),
        "days": days_tbl,
        "interests_top": [k for k, _ in res.identity.interests.most_common(8)],
        "opinion_topics": sorted(res.identity.opinions),
    }


def day_report(res, delivered, days):
    """A readable timeline per day: inner life and visible posts (like DAY.md section 2)."""
    lines = []
    items = [(t, "inner", k, txt) for t, k, txt in res.diary] + \
            [(x["t"], "inner", x["kind"], x["text"][:90]) for x in res.log if x["kind"] in ("reflect", "research")] + \
            [(x["t"], "post", x["kind"] + (f"/{x['opp']}" if x["opp"] else ""), x["text"][:110])
             for x in res.log if x["outcome"] == "posted"]
    items.sort(key=lambda z: z[0])
    cur = None
    for t, where, k, txt in items:
        d = int(t // 86400)
        if d != cur:
            n = sum(1 for e in delivered if e.kind == "msg" and int(e.t // 86400) == d and e.user != "ai")
            lines.append(f"\n## day {d} ({n} messages from people)")
            cur = d
        s = int(t % 86400)
        tag = "   (inside)" if where == "inner" else "-> POST   "
        lines.append(f"{s // 3600:02d}:{s % 3600 // 60:02d} {tag} [{k}] {txt}")
    return "\n".join(lines)
