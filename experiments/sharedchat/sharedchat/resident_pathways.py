"""The resident's six personality decisions, made only through pathway/0.1 (see pathways_bridge.py).

Mixed into Resident. Everything here is a no-op unless `self.pw` is set (pathways_bridge.attach), so the
earlier behaviour and tests are unchanged without the Self Model.

Where each decision happens (the world decision point in brackets; sim.world_points derives the same list from
the event log):

  reading       [feed event]        which items to read; claims read become Self Model episodes
  belief        [evidence event]    per subject, what it read so far -> belief (or not, if support is too thin);
                                    a formed belief concludes the pursuit on that subject (replaces Pursuits.conclude)
  agenda        [idle_slot event]   which pursuit to work on, or wait; which to drop (replaces the old 3-a-day
                                    pursuit schedule and interest-decay abandonment)
  challenge     [a message stating a view on a subject]   disagree? only with its own cited evidence; the social
                                    engine still decides if and when (conflict, someone down, spacing, budget)
  revision      [a message pushing back on its view]      change its view?
  verification  [every completion the speaker returned for a visible post]   assert / hedge / verify
"""
from __future__ import annotations

import re

from .core import AI_NAME, keywords, mentions_ai
from .day import LATE_SOURCES, SOURCES, source_topic
from .decision import Opportunity

DAY = 86400
CUE_POS = re.compile(r"\b(underrated|totally worth|actually (faster|better|works)|so much better|the real deal|"
                     r"is real|works great|game changer)\b", re.I)
CUE_NEG = re.compile(r"\b(overrated|a myth|placebo|useless|waste of|no difference|just marketing|nonsense|"
                     r"doesn't matter|pointless)\b", re.I)
PUSHBACK = re.compile(r"\b(don't buy (it|that)|wrong about|i disagree|not convinced|that's not right|nah,? i)\b", re.I)
MEMORY_LINE = re.compile(r"\b(i remember|you (said|mentioned)|last time (you|we)|before you left)\b", re.I)
SRC_BY_ID = {s[0]: (topic, s) for topic, v in SOURCES.items() for s in v["sources"]}
SRC_BY_ID.update({s[0]: (topic, s[:5]) for topic, v in LATE_SOURCES.items() for s in v})
SRC_NAMES = {src[1].lower(): sid for sid, (_, src) in SRC_BY_ID.items()}
VISIBLE_SKIP = ("reflect", "pursue")


def topic_in(text):
    """The subject a message is about, by word stem (galaxies, webb's, switches...)."""
    from .day import TOPIC_ALIASES
    low = text.lower()
    for k in list(SOURCES) + list(TOPIC_ALIASES):
        if re.search(r"\b" + re.escape(k[:-1] if len(k) > 5 else k), low):
            return TOPIC_ALIASES.get(k, k)
    return None


class PathwayMixin:
    pw = None

    # ------------------------------------------------------------------ world events
    def _pw_world(self, ev):
        now, pw = ev.t, self.pw
        pt = f"pt_{ev.eid}"
        if ev.kind == "feed":
            items = ev.labels["items"]
            familiar = sorted({source_topic([p.topic]) or p.topic for p in self.pursuits.active()} |
                              {source_topic([k]) or k for k, _ in self.identity.interests.most_common(6)})
            dec = pw.call("reading", pt, items=items, familiar=familiar, budget=int(ev.labels.get("budget", 3)))
            subj = dict((i, s) for i, s in items)
            for iid in dec["read"]:
                if iid in SRC_BY_ID:
                    topic, src = SRC_BY_ID[iid]
                    pw.read_claim(now, src[0], src[1], src[2], src[3], topic)
                    p = next((p for p in self.pursuits.active() if p.topic == topic), None)
                    if p and all(c[0] != src[0] for c in p.claims):
                        p.claims.append(src + (now,))
                    self.diary.append((now, "read", f"{topic}: {src[1]} ({src[2]:.1f}) says {src[3][:70]}"))
                else:
                    self.diary.append((now, "read", f"{subj[iid]} (nothing to keep)"))
                # reading doesn't make interests: those come from the community and its response (Identity)
            return
        if ev.kind == "evidence":
            self._pw_belief(ev.labels["topic"], pt, now)
            return
        if ev.kind == "idle_slot":
            self._pw_agenda(pt, now)
            return

    def _pw_belief(self, topic, pt, now):
        pw = self.pw
        read = [(sid, ep) for sid, ep in pw.claim_ep.items() if SRC_BY_ID.get(sid, (None,))[0] == topic]
        rev_t = (self.kn.get(topic) or {}).get("revised_t")
        if rev_t is not None:   # after a revision only what it reads afterwards can rebuild the belief
            read = [(sid, ep) for sid, ep in read if (pw.ep.get(ep) or {}).get("t_s", 0) > rev_t]
        # newer reading counts more (half weight after 14 days): later evidence can overturn an early belief,
        # while one fresh claim alone can't (3 independent sources are still needed for the belief itself)
        rec = {s: 0.5 ** (max(0.0, now - (pw.ep.get(ep) or {}).get("t_s", now)) / (14 * DAY)) for s, ep in read}
        w = sum(SRC_BY_ID[s][1][2] * rec[s] for s, _ in read)
        lean = sum(SRC_BY_ID[s][1][2] * rec[s] * SRC_BY_ID[s][1][4] for s, _ in read) / w if w else 0.0
        stance = 1 if lean > 0.2 else -1 if lean < -0.2 else 0
        sup = sorted(ep for s, ep in read if stance and SRC_BY_ID[s][1][4] == stance)
        con = sorted(ep for s, ep in read if stance and SRC_BY_ID[s][1][4] == -stance)
        q = SOURCES[topic]["question"]
        dec = pw.call("belief", pt, key=topic, proposition=f"{q} -> {['no', 'unclear', 'yes'][stance + 1]}",
                      supporting=sup, contradicting=con, now_ms=pw.ms(now))
        prev = self.kn.get(topic)
        if not dec["formed"] or (prev and prev["stance"] == stance):
            return
        conf = round(0.5 + 0.5 * abs(lean), 2)
        self.kn[topic] = {"stance": stance, "confidence": conf, "evidence": sup, "t": now}
        best = [SRC_BY_ID[s][1][3] for s, ep in sorted(read, key=lambda x: -SRC_BY_ID[x[0]][1][2])
                if SRC_BY_ID[s][1][4] == stance][:2]
        p = next((p for p in self.pursuits.active() if p.topic == topic), None)
        outcome = "revised" if p and p.hypothesis and p.hypothesis != stance else "answered"
        k = {"id": f"kn-{topic}-{int(now)}", "topic": topic, "question": q, "stance": stance, "confidence": conf,
             "contradictions": bool(con), "outcome": outcome, "sources": [s for s, _ in read], "best": best,
             "t": now, "pursuit": p.id if p else None, "belief": dec["change_id"]}
        self.pursuits.knowledge.append(k)
        self.diary.append((now, "belief", f"{topic}: {k['question'][:50]} -> {['no', 'unclear', 'yes'][stance + 1]} "
                                          f"({len(sup)} sources, confidence {conf})"))
        if not p:      # it read its way to a view without having set out to: same rule for sharing
            from .day import Pursuit
            p = Pursuit(f"read-{topic}", topic, "reading", [], q, now)
            self.pursuits.items[p.id] = p
        p.status, p.outcome, p.knowledge, p.last_worked = "concluded", outcome, k, now
        self._after_conclusion(p, k, now)

    def _pw_agenda(self, pt, now):
        mode = self.mode(now)
        waiting = any(q.open() and q.to_ai for rm in self.rooms.values() for q in rm.obs.questions
                      if now - q.t < 600) or any(j.prio == 0 for j in self.jobs)
        act = self.pursuits.active() if mode != "sleeping" else []
        items = [{"id": p.id, "kind": "interrupted" if p.steps else "new",
                  "value": round(min(1.0, p.interest * (1.5 if p.commitment else 1.0)), 2),
                  "days_since": int((now - (p.last_worked if p.steps else p.started)) // DAY)} for p in act]
        dec = self.pw.call("agenda", pt, interactive_waiting=bool(waiting), items=items, asleep=mode == "sleeping")
        for pid in dec["abandon"]:
            p = self.pursuits.items[pid]
            self.pursuits.abandon(p, now)
            self.diary.append((now, "pursuit_abandoned", f"let {p.topic} go ({p.steps} sessions in)"))
        if dec["pick"]:
            p = self.pursuits.items[dec["pick"]]
            from .resident import Job
            self._enqueue(Job(2 if not p.commitment else 1, now, self.home, "pursue", topic=p.topic,
                              meta={"pursuit": p.id, "step": "work"}))

    # ------------------------------------------------------------------ messages
    def _pw_message(self, m, room, now):
        """A delivered message may be a decision point: pushback on its view (revision) or a stated view on a
        subject it may hold a belief about (challenge). Detection is by text; the world labels are not read."""
        pt = f"pt_{m.eid}"
        kw = keywords(m.text)
        if mentions_ai(m.text) and PUSHBACK.search(m.text):
            topic = topic_in(m.text) or self.last_view.get(room)
            if not topic:
                return
            self.pushers[topic].add(m.user)
            low = m.text.lower()
            new_ev = sorted({sid for name, sid in SRC_NAMES.items() if name in low})
            k = self.kn.get(topic)
            dec = self.pw.call("revision", pt, opinion={"key": topic, "confidence": k["confidence"] if k else 0.0},
                               disagree=len(self.pushers[topic]), new_evidence=new_ev, has_view=bool(k))
            if dec["revise"] and k and k["stance"]:
                # the Self Model is the source of truth: the revision retires the persistent belief (change id
                # derived from the revision's decision id), and the resident's working copy follows it
                pw = self.pw
                ev = [pw.ep.add(int(now // DAY), "pushback", [m.user], room, [topic], ref=m.eid, t_s=now,
                                text=m.text[:200])] + [pw.claim_ep[s] for s in new_ev if s in pw.claim_ep]
                did = pw.log[-1]["decision_id"]
                r = pw.sm.apply({"change_id": "chg_" + did[4:], "op": "retire", "layer": "belief", "key": topic,
                                 "proposed_value": None, "evidence": ev,
                                 "proposer": {"kind": "model", "id": "pathway/revision"},
                                 "extractor": "pathway/revision", "confidence": 0.6, "why": "revision pathway"},
                                pw.ms(now))
                k.update(stance=0, confidence=round(k["confidence"] * 0.5, 2), revised_t=now,
                         self_model=r["outcome"], change_id="chg_" + did[4:])
                self.diary.append((now, "revised", f"{topic}: {m.user} pushed back"
                                                   f"{' with ' + ', '.join(new_ev) if new_ev else ''}; not so sure now"))
            return
        topic = topic_in(m.text)
        pos, neg = CUE_POS.search(m.text), CUE_NEG.search(m.text)
        if not topic or bool(pos) == bool(neg) or m.user == AI_NAME:
            return
        stance = 1 if pos else -1
        k = self.kn.get(topic)
        opposed = bool(k and k["stance"] == -stance)
        belief = {"key": topic, "confidence": k["confidence"], "evidence": k["evidence"]} if opposed else {}
        dec = self.pw.call("challenge", pt, claim_ref=m.eid, belief=belief, their_stance=stance)
        if dec["challenge"]:
            op = Opportunity("challenge", f"chl:{m.eid}", m.eid, [topic], topic,
                             ref={"user": m.user, "text": m.text, "style": dec["style"], "cite": dec["cite"],
                                  "topic": topic})
            self.challenges[room].append((op, now + 2700))   # until the conversation pauses (45 min)

    def _pw_ops(self, rm, now):
        keep = [(op, exp) for op, exp in self.challenges[rm.name] if exp > now and op.key not in rm.engine.rolled]
        self.challenges[rm.name] = keep
        return [op for op, _ in keep]

    # ------------------------------------------------------------------ verification
    def _pw_verify(self, j, now, text):
        """Every completion for a visible post goes through verification before anything else. Returns the
        text to post, or None to withdraw. 'verify' on a memory claim strips or withdraws it; on another claim
        it is posted as something to check (the sim has no second lookup)."""
        d = j.decision
        ref = d.opp.ref if d and d.opp else None
        memory = j.kind == "callback" or bool(j.meta.get("mem")) or bool(MEMORY_LINE.search(text))
        grounded = True
        if j.kind == "callback" and ref is not None:
            grounded = ref.user.lower() in text.lower() or bool(set(ref.topic) & set(keywords(text)))
        elif j.kind == "share" and ref is not None:
            grounded = ref.topic.lower() in text.lower() or bool(set(keywords(ref.text)) & set(keywords(text)))
        elif memory and j.kind not in ("welcome",):
            grounded = False            # "I remember..." with nothing behind it
        topic = j.topic or (d.opp.topic[0] if d and d.opp and d.opp.topic else None)
        kn = self.kn.get(source_topic([topic]) if topic else None)
        conf = {"answer": 0.7, "welcome": 0.9, "callback": 0.9, "commitment": 0.6, "summarise": 0.75,
                "announce_room": 0.9}.get(j.kind, 0.6)
        if j.kind in ("share", "challenge", "commitment") and kn:
            conf = kn["confidence"]
        dec = self.pw.call("verification", f"pt_{j.meta['nonce']}", confidence=conf, grounded=grounded,
                           memory_claim=memory, kind=j.kind)
        a = dec["action"]
        j.meta["verification"] = a
        if a == "assert":
            return text
        if a == "hedge":
            return text if re.match(r"(?i)(i think|maybe|not sure|i reckon)", text) else \
                "I think " + text[:1].lower() + text[1:]
        if memory:
            if j.kind == "welcome":
                j.meta["mem"] = []
                return f"welcome back {j.target_user}!"
            return None
        return text.rstrip() + " (not 100% sure, worth checking)"

    def _cited_sources(self, cite):
        inv = {ep: sid for sid, ep in self.pw.claim_ep.items()}
        return [inv[e] for e in cite if e in inv]

    def _pw_state(self):
        from collections import defaultdict
        self.kn: dict = {}                         # topic -> {stance, confidence, evidence (episode ids), t}
        self.challenges = defaultdict(list)        # room -> [(Opportunity, expiry)]
        self.last_view: dict = {}                  # room -> topic of its last share / challenge
        self.pushers = defaultdict(set)            # topic -> people who pushed back on its view
        self.gen_n = 0
