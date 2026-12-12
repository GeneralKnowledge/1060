"""Rule-based reflection stand-in (L1). It turns the day's and week's episodes into Self Model proposals the way a
model reflection will (IDENTITY_SPEC 5.2), so the runtime's rules can be exercised without a model. It is NOT the
reflection design: P4 replaces it with model activities. Every proposal carries a deterministic change_id, so
re-running an interrupted day applies nothing twice."""
from __future__ import annotations

from collections import Counter, defaultdict

# Signals and the dimension they point at. Each dimension has a positive and a negative signal, so feedback with
# no pattern (random signs) nets out; a steady one-sided signal still counts as consistent experience (open: Q2b).
KIND_DIM = {"laugh": ("playfulness", +1), "groan": ("playfulness", -1),
            "engage": ("sociability", +1), "told_off": ("sociability", -1),
            "thanks": ("empathy", +1), "unhelpful": ("empathy", -1)}
TOPIC_KINDS = {"engage", "laugh", "reflected", "thanks"}
DAY_MS = 86_400_000


class RuleReflector:
    def __init__(self, sm, episodes, extractor="lab/rules-v1"):
        self.sm, self.ep, self.extractor = sm, episodes, extractor
        self.me = {"kind": "model", "id": extractor}

    def _p(self, tag, n, **kw):
        base = {"proposer": self.me, "extractor": self.extractor, "confidence": 0.6}
        base.update(kw)
        return base

    def daily(self, day, now_ms, opinion_candidates=None):
        return self.sm.reflect(f"{self.sm.entity_id}_d{day}", lambda: self._daily_plan(day, opinion_candidates), now_ms)

    def _daily_plan(self, day, opinion_candidates):
        eps = self.ep.on_day(day)
        props, n = [], 0
        by_topic = defaultdict(list)
        for e in eps:
            if e["kind"] in TOPIC_KINDS:
                for t in e["topics"]:
                    by_topic[t].append(e["item_id"])
        for t, ids in sorted(by_topic.items()):
            n += 1
            if self.sm.get("interest", t):
                props.append(self._p(f"d{day}", n, op="strengthen", layer="interest", key=t, delta=round(0.05 * len(ids), 4),
                                     evidence=ids, why=f"came up again in {len(ids)} moments on day {day}"))
            else:
                props.append(self._p(f"d{day}", n, op="create", layer="interest", key=t, evidence=ids,
                                     proposed_value=f"people engaged with me about {t}",
                                     why=f"first engaged with {t} on day {day}"))
        # per-person: being told off by someone becomes a relationship note about them (6.4), not a global change
        recent = self.ep.between(max(0, day - 13), day)
        for person in sorted({p for e in eps if e["kind"] == "told_off" for p in e["people"]}):
            ids = [e["item_id"] for e in recent if e["kind"] == "told_off" and person in e["people"]]
            n += 1
            props.append(self._p(f"d{day}", n, op="set", layer="relationship", key=person, evidence=ids,
                                 proposed_value={"note": "has told me I talk too much; keep it short with them",
                                                 "talk_less": True},
                                 why=f"{person} told me off {len(ids)} times in two weeks"))
        for t, text in sorted((opinion_candidates or {}).items()):
            ids = [e["item_id"] for e in recent if t in e["topics"]]
            n += 1
            props.append(self._p(f"d{day}", n, op="create" if not self.sm.get("opinion", t) else "revise",
                                 layer="opinion", key=t, evidence=ids,
                                 proposed_value={"stance": text[:400], "reasons": [f"from {len(ids)} conversations"],
                                                 "confidence": 0.5},
                                 why=f"reflected on {t}"))
        return props

    def weekly(self, week, now_ms):
        out = self.sm.reflect(f"{self.sm.entity_id}_w{week}a", lambda: self._week_plan(week), now_ms)
        self.sm.weekly_review(now_ms, self.signals(week))
        return out + self.sm.reflect(f"{self.sm.entity_id}_w{week}b", lambda: self._set_point_plan(week), now_ms)

    def signals(self, week):
        """Per dimension this week: net signal (positive minus negative episodes) and how many there were. The runtime
        turns them into valence (net / n) for the baseline, so the volume of feedback does not count as change."""
        eps = self.ep.between(week * 7, week * 7 + 6)
        out = {d: {"net": 0, "n": 0} for d, _ in KIND_DIM.values()}
        for e in eps:
            if e["kind"] in KIND_DIM:
                d, sgn = KIND_DIM[e["kind"]]
                out[d]["net"] += sgn
                out[d]["n"] += 1
        return out

    def _week_plan(self, week):
        d0, d1 = week * 7, week * 7 + 6
        out, n = [], 0
        eps = self.ep.between(d0, d1)
        for dim in sorted({d for d, _ in KIND_DIM.values()}):
            sig = [(s, e) for e in eps for k, (d, s) in KIND_DIM.items() if d == dim and e["kind"] == k]
            net = sum(s for s, _ in sig)
            if len(sig) >= 3 and abs(net) >= 3:
                ids = [e["item_id"] for s, e in sig if s == (1 if net > 0 else -1)]
                n += 1
                out.append(self._p(f"w{week}", n, op="strengthen" if net > 0 else "weaken",
                                   layer="temperament", key=dim, delta=round(0.01 * net, 4),
                                   evidence=ids, why=f"net {net:+d} signals this week"))
        return out

    def _set_point_plan(self, week):
        d1 = week * 7 + 6
        out, n = [], 0
        # set point: only at the end of a baseline window; 4 weeks of evidence, >= 12 signals, >= 60% net agreement.
        # The runtime also checks the reviews, people, single-source cap and the deviation from the frozen reference.
        if (week + 1) % self.sm.rules["baseline_window_weeks"]:
            return out
        eps4 = self.ep.between(max(0, d1 - 27), d1)
        for dim in sorted({d for d, _ in KIND_DIM.values()}):
            sig = [(s, e) for e in eps4 for k, (d, s) in KIND_DIM.items() if d == dim and e["kind"] == k]
            net = sum(s for s, _ in sig)
            if len(sig) >= 12 and abs(net) / len(sig) >= 0.6:
                ids = [e["item_id"] for s, e in sig if s == (1 if net > 0 else -1)]
                if len({p for i in ids for p in self.ep.get(i)["people"]}) >= 3:
                    n += 1
                    out.append(self._p(f"w{week}", n, op="revise", layer="temperament", key=dim,
                                       delta=0.05 if net > 0 else -0.05, evidence=ids,
                                       why="four weeks of consistent experience"))
        return out
