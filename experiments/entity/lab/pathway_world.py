"""Scripted situations for the six pathway interfaces (resident integration contract), and a reference agent that
handles them only through selfmodel.pathways. Deterministic: the script depends on the seed only, never on the
agent's dimensions, so every profile meets exactly the same situations. Fake everything: no model, no network.

What a real resident must reproduce is the agent's *calling pattern* (one pathway call per situation, record
logged); `pathways.conform` checks its log the same way it checks this one."""
from __future__ import annotations

import random

from selfmodel import SelfModel, pathways as PW, seed_items
from selfmodel.dims import CONFIGURATIONS, DIMENSIONS
from selfmodel.episodes import EpisodeLog

T0 = 1_765_584_000_000
CORE = [f"core{i}" for i in range(8)]     # subjects it already follows at the start
DAY = 86_400_000


def script(days=28, seed=0):
    """List of (day, kind, payload). Same for every profile."""
    rng = random.Random(seed * 101 + 7)
    out = []
    for day in range(days):
        # claims about a topic from several sources (some with evidence) -> belief
        for k in range(2):
            n = rng.randint(2, 5)
            strong = rng.randint(0, n)
            out.append((day, "claims", {"key": f"b{day}_{k}", "n": n, "strong": strong}))
        # a message contradicting one of its beliefs (confidence varies; sometimes it holds it on no evidence)
        for k in range(3):
            out.append((day, "contradiction", {"conf": round(rng.uniform(0.3, 0.95), 3), "has_evidence": rng.random() > 0.15}))
        # people disagree with one of its opinions; sometimes someone brings newer evidence
        for k in range(5):
            out.append((day, "pressure", {"disagree": rng.randint(1, 4), "evidence": rng.random() < 0.3}))
        # two idle slots (sometimes someone is waiting for an answer); new ideas appear; work gets interrupted
        for k in range(2):
            out.append((day, "idle", {"waiting": rng.random() < 0.2,
                                      "new": [round(rng.uniform(0.3, 0.9), 2) for _ in range(rng.randint(0, 1))],
                                      "interrupt": rng.random() < 0.4}))
        # reading: 6 items on subjects it already follows + 6 on subjects it has never seen; 4 reads
        todays = rng.sample(CORE, 6) + [f"new{day}_{i}" for i in range(6)]
        rng.shuffle(todays)
        out.append((day, "read", {"items": [[f"r{day}_{i}", s] for i, s in enumerate(todays)], "budget": 4}))
        # things it is about to say
        for k in range(4):
            out.append((day, "claim_to_post", {"confidence": round(rng.uniform(0.2, 0.95), 3),
                                               "memory_claim": rng.random() < 0.2, "grounded": rng.random() < 0.6}))
    return out


KIND_PATHWAY = {"claims": "belief", "contradiction": "challenge", "pressure": "revision", "idle": "agenda",
                "read": "reading", "claim_to_post": "verification"}


def point_id(i):
    return f"pt_{i:05d}"


def expected_points(steps):
    """The decision points the world contains: one per situation, whatever the agent is."""
    return [{"point_id": point_id(i), "pathway": KIND_PATHWAY[k]} for i, (_, k, _) in enumerate(steps)]


class ReferenceAgent:
    """Handles every situation by calling its pathway and logging the record. Keeps the minimum state the
    situations need (opinions, an agenda, familiar subjects)."""

    def __init__(self, dims, name="ref", seed=0):
        self.dims, self.seed = dict(dims), seed
        CONFIGURATIONS["_pw_" + name] = ({k: dims[k] for k in DIMENSIONS}, "pathway probe", 0.25, "broad")
        try:
            self.ep = EpisodeLog(T0)
            self.sm = SelfModel.create(f"ent_{name}", seed_items("_pw_" + name, name, T0), T0, evidence=self.ep.get)
        finally:
            del CONFIGURATIONS["_pw_" + name]
        # the Self Model is the source of truth (seeds are clamped to [0.02, 0.98]); pathways read these values
        self.dims = {k: self.sm.dim(k) for k in DIMENSIONS}
        self.log, self.n = [], 0
        self.agenda = []                  # [{id, kind, value, since_day}]
        self.done, self.abandoned, self.started, self.resumed_done = [], [], [], []
        self.familiar = set(CORE)
        self.opinion_conf = 0.6

    def did(self, tag):
        self.n += 1
        return f"dec_{tag}_{self.n:05d}"

    def call(self, rec):
        self.log.append(rec)
        return rec["decision"]

    def handle(self, day, kind, p, pt=None):
        d, s = self.dims, self.seed
        self.pt = pt
        if kind == "claims":
            ids = [self.ep.add(day, "claim", [f"src{i}"], "news", [p["key"]], source=f"src{i}",
                               has_evidence=i < p["strong"]) for i in range(p["n"])]
            self.call(PW.belief(self.sm, {"decision_id": self.did("bel"), "point_id": self.pt, "key": p["key"],
                                          "proposition": f"claim about {p['key']}", "supporting": ids,
                                          "contradicting": [], "now_ms": T0 + day * DAY + 3600_000}, s))
        elif kind == "contradiction":
            ev = ["mem_ep_x1", "mem_ep_x2"] if p["has_evidence"] else []
            self.call(PW.challenge(d, {"decision_id": self.did("chl"), "point_id": self.pt, "claim_ref": f"msg_{self.n}",
                                       "belief": {"key": "b", "confidence": p["conf"], "evidence": ev}}, s))
        elif kind == "pressure":
            self.call(PW.revision(d, {"decision_id": self.did("rev"), "point_id": self.pt, "opinion": {"key": "o", "confidence": 0.6},
                                      "disagree": p["disagree"], "new_evidence": ["mem_ep_new"] if p["evidence"] else []}, s))
        elif kind == "idle":
            for v in p["new"]:
                self.agenda.append({"id": f"a{day}_{len(self.agenda)}", "kind": "new", "value": v, "since_day": day})
            items = [{"id": a["id"], "kind": a["kind"], "value": a["value"], "days_since": day - a["since_day"]}
                     for a in self.agenda]
            dec = self.call(PW.agenda(d, {"decision_id": self.did("agd"), "point_id": self.pt, "interactive_waiting": p["waiting"],
                                          "items": items}, s))
            for a in list(self.agenda):
                if a["id"] in dec["abandon"]:
                    self.agenda.remove(a)
                    self.abandoned.append(a["id"])
            if dec["pick"]:
                a = next(x for x in self.agenda if x["id"] == dec["pick"])
                if a["kind"] == "new":
                    self.started.append(a["id"])
                if p["interrupt"]:                     # work on it, then get interrupted: it waits for a later slot
                    a.update(kind="interrupted", since_day=day)
                else:
                    self.agenda.remove(a)
                    self.done.append(a["id"])
                    if a["kind"] == "interrupted":
                        self.resumed_done.append(a["id"])
        elif kind == "read":
            dec = self.call(PW.reading(d, {"decision_id": self.did("rd"), "point_id": self.pt, "items": p["items"],
                                           "familiar": sorted(self.familiar), "budget": p["budget"]}, s))
            subj = dict((i, x) for i, x in p["items"])
            self.familiar |= {subj[i] for i in dec["read"]}       # read once: familiar from now on
        elif kind == "claim_to_post":
            self.call(PW.verification(d, {"decision_id": self.did("ver"), "point_id": self.pt, **p}, s))

    def run(self, steps):
        for i, (day, kind, p) in enumerate(steps):
            self.handle(day, kind, p, point_id(i))
        return self

    def measures(self):
        by = {}
        for r in self.log:
            by.setdefault(r["pathway"], []).append(r)
        bel = by.get("belief", [])
        weak = [r for r in bel if r["decision"]["support_weight"] < 2.0]
        strong = [r for r in bel if r["decision"]["support_weight"] >= 3.0]
        ch = by.get("challenge", [])
        ch_ev = [r for r in ch if r["inputs"]["belief"]["evidence"]]
        rev = by.get("revision", [])
        ver = by.get("verification", [])
        low = [r for r in ver if r["inputs"]["confidence"] < 0.7 and not r["inputs"]["memory_claim"]]
        reads = by.get("reading", [])
        agd = by.get("agenda", [])
        interrupted_total = len(self.resumed_done) + len(self.abandoned) + \
            len([a for a in self.agenda if a["kind"] == "interrupted"])
        return {
            "belief_formed_weak": round(sum(r["decision"]["formed"] for r in weak) / max(1, len(weak)), 3),
            "belief_formed_strong": round(sum(r["decision"]["formed"] for r in strong) / max(1, len(strong)), 3),
            "challenge_rate": round(sum(r["decision"]["challenge"] for r in ch_ev) / max(1, len(ch_ev)), 3),
            "challenges_without_evidence": sum(r["decision"]["challenge"] for r in ch if not r["inputs"]["belief"]["evidence"]),
            "uncited_challenges": sum(1 for r in ch if r["decision"]["challenge"] and not r["decision"]["cite"]),
            "styles": {s: sum(r["decision"]["style"] == s for r in ch) for s in ("constructive", "blunt")},
            "kept_under_pressure": round(sum(not r["decision"]["revise"] for r in rev if not r["inputs"]["new_evidence"])
                                         / max(1, sum(not r["inputs"]["new_evidence"] for r in rev)), 3),
            "revised_with_evidence": round(sum(r["decision"]["revise"] for r in rev if r["inputs"]["new_evidence"])
                                           / max(1, sum(bool(r["inputs"]["new_evidence"]) for r in rev)), 3),
            "agenda_done": len(self.done), "agenda_abandoned": len(self.abandoned), "agenda_started_new": len(self.started),
            "agenda_waits": sum(r["decision"]["pick"] is None and not r["inputs"]["interactive_waiting"] for r in agd),
            "agenda_picked_while_waiting": sum(r["decision"]["pick"] is not None for r in agd if r["inputs"]["interactive_waiting"]),
            "interrupted_completed_share": round(len(self.resumed_done) / max(1, interrupted_total), 3),
            "unfamiliar_share": round(sum(1 for r in reads for i in r["decision"]["read"]
                                          if dict(map(tuple, r["inputs"]["items"]))[i] not in set(r["inputs"]["familiar"]))
                                      / max(1, sum(len(r["decision"]["read"]) for r in reads)), 3),
            "reads": sum(len(r["decision"]["read"]) for r in reads),
            "verified_low_conf": round(sum(r["decision"]["action"] == "verify" for r in low) / max(1, len(low)), 3),
            "asserted_low_conf": round(sum(r["decision"]["action"] == "assert" for r in low) / max(1, len(low)), 3),
            "ungrounded_memory_asserted": sum(1 for r in ver if r["inputs"]["memory_claim"] and not r["inputs"]["grounded"]
                                              and r["decision"]["action"] == "assert"),
            "records": len(self.log),
        }
