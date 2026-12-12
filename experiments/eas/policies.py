"""The three behaviours compared in the EAS experiment, all on the same community and the same GPU model.

- Chatbot: answers every human message, one interactive request each, FIFO.
- BatchedObserver: reads each channel in batches every `period` seconds (one request per batch), decides by rules,
  answers mentions / welcomes / moderates / occasionally contributes. FIFO.
- Entity: CPU intake + observer, ActivityManager (activities with classes, deadlines, cancellation, agenda,
  conversational budget), thinking separated from speaking, background understanding / consolidation / research,
  scheduled with priorities and pausing (gpu mode "eas"; ablation: the same entity on a FIFO scheduler).
"""
import random

from activity import AUTONOMOUS, Activity, ActivityManager, SocialJudge
from community import BOT, topics_of
from gpu_sim import Job

CTX_CAP = 4096          # tokens of channel history a rebuild re-reads (sliding window)


class Base:
    name = "base"

    def __init__(self, world, gpu, seed):
        self.w = world
        self.gpu = gpu
        self.rng = random.Random(seed * 31 + 7)
        self.channels = world.channels
        self.ch_tok = {c: 0 for c in self.channels}      # tokens in each channel so far
        self.unread = {c: 0 for c in self.channels}      # tokens the model has not read yet
        self.lat = []                               # interactive request TTFT samples
        self.jobs = []                              # research jobs (pause/resume accounting)
        self.trace = None                           # list -> every scheduler request is recorded (replay trace)
        self.req = 0
        self.req_by = {}
        self.next_t = None

    def _job(self, now, key, new, out, prio, kind, done, deadline=None, cancel=None, ctx=None, pausable=True,
             keep=True):
        self.req += 1
        self.req_by[kind] = self.req_by.get(kind, 0) + 1
        ch = key if key in self.ch_tok else None
        j = Job(now, key, min(CTX_CAP, ctx if ctx is not None else (self.ch_tok.get(ch, 0) if ch else 0)), new, out,
                prio=prio, deadline=deadline, cancel=cancel, done=done, kind=kind, pausable=pausable, keep=keep)
        self.gpu.submit(j)
        if self.trace is not None:
            self.trace.append(dict(t=round(now, 3), conversation=key, cls=kind, rank=prio,
                                   priority="interactive" if j.interactive else "background",
                                   deadline_ms=None if deadline is None else int((deadline - now) * 1000),
                                   pausable=bool(pausable and not j.interactive), ctx=j.ctx, new=new, max_tokens=out))
        if kind == "research":
            self.jobs.append(j)
        return j

    def on_message(self, m, now):
        if m.user == BOT:
            return
        self.w.observe(m)
        self.ch_tok[m.ch] += m.tok
        self.unread[m.ch] += m.tok

    def tick(self, now):
        pass


class Chatbot(Base):
    name = "chatbot"

    def on_message(self, m, now):
        super().on_message(m, now)
        if m.user == BOT or m.kind == "join":
            return
        new = self.unread[m.ch] + 20
        self.unread[m.ch] = 0
        out = 100 if m.kind in ("question", "ask_bot") else (30 if m.kind in ("noise", "greet") else 60)

        def done(j, t, m=m):
            self.lat.append((j.t_first or t) - j.t_arr)
            self.w.bot_post(t, m.ch, "reply", target=m, moderation=(m.kind == "heated" and self.rng.random() < 0.5))
        self._job(now, m.ch, new, out, 0, "reply", done)


class BatchedObserver(Base):
    name = "observer"

    def __init__(self, world, gpu, seed, period=120.0, p_contribute=0.05):
        super().__init__(world, gpu, seed)
        self.period = period
        self.p_contribute = p_contribute
        self.batch = {c: [] for c in self.channels}
        self.next_t = period

    def on_message(self, m, now):
        super().on_message(m, now)
        if m.user != BOT:
            self.batch[m.ch].append(m)

    def tick(self, now):
        if now < self.next_t:
            return
        self.next_t = now + self.period
        for ch in self.channels:
            msgs = self.batch[ch]
            if not msgs:
                continue
            self.batch[ch] = []
            new = self.unread[ch] + 40
            self.unread[ch] = 0

            def read_done(j, t, ch=ch, msgs=msgs):
                self.lat.append((j.t_first or t) - j.t_arr)
                self._decide(ch, msgs, t)
            self._job(now, ch, new, 16, 0, "read", read_done)

    def _speak(self, now, ch, target, out, kind="reply", moderation=False):
        def done(j, t):
            self.w.bot_post(t, ch, kind, target=target, moderation=moderation)
        self._job(now, ch, 20, out, 0, "speak", done)

    def _decide(self, ch, msgs, now):
        real = [m for m in msgs if not m.obs.get("spam")]
        for m in real:
            if m.obs.get("mention"):
                self._speak(now, ch, m, 100 if m.obs.get("question") else 40, "answer")
            elif m.obs.get("join") or (m.kind == "greet" and m.user.startswith("new")):
                if m.obs.get("join"):
                    self._speak(now, ch, m, 60, "welcome")
        heated = [m for m in real if m.obs.get("heated")]
        if len(heated) >= 3:
            self._speak(now, ch, heated[-1], 60, "moderate", moderation=True)
        for i, m in enumerate(real):
            if m.obs.get("question") and not m.obs.get("mention"):
                later = [x for x in real[i + 1:] if x.obs.get("reply_to") == m.id]
                if not later and now - m.t >= 60 and self.rng.random() < 0.5:
                    self._speak(now, ch, m, 90, "contribute")
        if real and self.rng.random() < self.p_contribute:
            self._speak(now, ch, real[-1], 80, "contribute")


class _Adapter:
    """Scheduler adapter for the ActivityManager in the simulation: Activity -> gpu_sim.Job."""

    def __init__(self, ent):
        self.e = ent

    def submit(self, a, now):
        e = self.e

        def done(j, t, a=a):
            if j.interactive:
                e.lat.append((j.t_first or t) - j.t_arr)
            e.am.finished(a, t)
            if a.on_done:
                a.on_done(a, t)

        def cancel(t, a=a):
            why = e.am.check_cancel(a, t)
            if why:
                e.am.finished(a, t, cancelled=True, reason=why)
                return True
            return False
        j = e._job(now, a.key, a.new_tokens, a.max_tokens, a.prio, a.cls, done, deadline=a.deadline, cancel=cancel,
                   ctx=a.ctx_tokens, pausable=a.pausable, keep=a.cls not in ("research", "consolidate"))
        j.request_id = a.request_id        # the same handle serve.py's POST /v1/cancel takes

    def busy_share(self, now):
        return self.e.busy_ewma

    def interactive_waiting(self):
        return any(j.interactive for j in self.e.gpu.wait)


class Entity(Base):
    name = "entity"

    def __init__(self, world, gpu, seed, p_direct=0.95, p_casual=0.5, tick=15.0, appetite=1, spare_busy=0.55,
                 judge_scale=1.0, compute_share=0.3, talk_per_hour=6):
        super().__init__(world, gpu, seed)
        # appetite = research activities it may run at once; spare_busy = GPU busy share under which it starts them
        self.am = ActivityManager(_Adapter(self), rng=self.rng, research_slots=appetite, spare_busy=spare_busy,
                                  compute_share=compute_share, max_unprompted_per_hour=talk_per_hour)
        self.p_casual = p_casual
        self.research_rounds = {}   # topic -> research rounds done
        self.research_shared = {}   # topic -> [posts, engaged]
        self.appetite = appetite
        self.judge = SocialJudge(random.Random(seed * 17 + 1), scale=judge_scale)
        self.period = tick
        self.next_t = tick
        self.p_direct = p_direct
        # the entity's own interests: drawn once from its seed, drift with experience (never authored by us)
        from community import ALL_TOPICS
        self.taste = {t: self.rng.uniform(0.2, 1.0) for t in ALL_TOPICS}
        self.people = {}            # user -> {topic: count}  (person memory)
        self.ch_state = {c: dict(last_h=-1e9, last_post=-1e9, heated=[], open_q=[], recent=[], understanding=None,
                                 since_cons=0, mods={}, last_interesting=-1e9)
                         for c in self.channels}
        self.spam_seen = {}
        self.cpu_actions = 0
        self.thoughts = 0
        self.thoughts_spoken = 0
        self.busy_ewma = 0.0
        self._last_busy = (0.0, 0.0)
        self.last_cons = 0.0
        self._considered = set()
        self.research_tok = 0

    # ---- CPU intake + observer (no GPU) -------------------------------------------------------------------------
    def on_message(self, m, now):
        if m.user == BOT:
            self.ch_state[m.ch]["recent"].append((m.t, BOT))
            return
        self.w.observe(m)
        o = m.obs
        S = self.ch_state[m.ch]
        if o["spam"]:
            n = self.spam_seen.setdefault(m.user, [])
            n.append(now)
            if len([t for t in n if now - t < 10]) == 5:
                self.cpu_actions += 1          # delete + timeout through governance (auto tier), no inference
            return
        self.ch_tok[m.ch] += m.tok
        S["recent"].append((m.t, m.user))
        S["recent"] = S["recent"][-30:]
        if o["topic"]:
            p = self.people.setdefault(m.user, {})
            p[o["topic"]] = p.get(o["topic"], 0) + 1
            self.am.notice(o["topic"], self.taste[o["topic"]] * 0.3, now)
        if o["noise"]:
            return                             # archived, not worth understanding
        S["last_h"] = now
        self.unread[m.ch] += m.tok
        # answered questions: only a message that replies to that question resolves it (unrelated chatter does not)
        if o.get("reply_to") is not None:
            S["open_q"] = [q for q in S["open_q"] if q.id != o["reply_to"]]
        if o["question"] and not o["mention"]:
            S["open_q"].append(m)
        if o["mention"] and o["question"]:
            if self.rng.random() < self.p_direct:      # a direct question to the entity
                self._direct(m, now)
        elif o["mention"]:
            if self.rng.random() < self.p_casual:      # a casual mention: a light reply, or let it pass
                a = Activity("mention", m.ch, now, self._take_unread(m.ch) + 10, 30, ctx_tokens=self.ch_tok[m.ch],
                             deadline=now + 60, reason="casual mention", target=m,
                             on_done=self._post_done(m.ch, "reply", m, uses_memory=self._knows(m.user)))
                self.am.propose(a, now)
        if o["join"]:
            self._welcome(m, now)
        if o["heated"]:
            # arguments are tracked per pair of people (several can run in one busy channel)
            S["heated"] = [(t, u) for t, u in S["heated"] if now - t < 180]
            other = next((u for t, u in reversed(S["heated"]) if u != m.user), None)
            S["heated"].append((now, m.user))
            if other is not None:
                pair = frozenset((m.user, other))
                n = sum(1 for t, u in S["heated"] if u in pair)
                if n >= 3 and now - S["mods"].get(pair, -1e9) > 300:
                    S["mods"][pair] = now
                    self._moderate(m, now, emergency=n >= 5)
        if not o["heated"] and not o["mention"]:
            self._maybe_understand(m.ch, now)

    def _knows(self, uid):
        return sum(self.people.get(uid, {}).values()) >= 3

    def _take_unread(self, ch):
        n = self.unread[ch]
        self.unread[ch] = 0
        return n

    def _post_done(self, ch, kind, target, topic=None, moderation=False, research=False, uses_memory=False):
        def done(a, t):
            self.ch_state[ch]["last_post"] = t
            self.ch_state[ch]["recent"].append((t, BOT))
            v = self.w.bot_post(t, ch, kind, target=target, topic=topic, moderation=moderation,
                                research=research, uses_memory=uses_memory)
            if topic and v in ("self", "stuck_helped"):
                self.taste[topic] = min(1.5, self.taste[topic] + 0.05)
            if research and topic:
                r = self.research_shared.setdefault(topic, [0, 0])
                r[0] += 1
                r[1] += int(self.w.last_engaged)
        return done

    def _direct(self, m, now):
        a = Activity("direct", m.ch, now, self._take_unread(m.ch) + 20, 100, ctx_tokens=self.ch_tok[m.ch],
                     deadline=now + 30, reason="mention", target=m,
                     on_done=self._post_done(m.ch, "answer", m, uses_memory=self._knows(m.user)))
        self.am.propose(a, now)

    def _welcome(self, m, now):
        a = Activity("community", "general", now, self._take_unread("general") + 20, 60,
                     ctx_tokens=self.ch_tok["general"], deadline=now + 600, reason="join", target=m,
                     on_done=self._post_done("general", "welcome", m))
        self.am.propose(a, now)

    def _moderate(self, m, now, emergency):
        a = Activity("moderation", m.ch, now, self._take_unread(m.ch) + 30, 60, ctx_tokens=self.ch_tok[m.ch],
                     deadline=now + 120, prio=0 if emergency else None, reason="argument", target=m,
                     on_done=self._post_done(m.ch, "moderate", m, moderation=True))
        self.am.propose(a, now)

    def _maybe_understand(self, ch, now):
        S = self.ch_state[ch]
        if S["understanding"] is not None or self.unread[ch] < 120:
            return
        n = self._take_unread(ch)

        def done(a, t, ch=ch):
            S["understanding"] = None
            S["since_cons"] += n
        a = Activity("understand", ch, now, n, 8, ctx_tokens=self.ch_tok[ch], reason="digest")
        S["understanding"] = a
        if not self.am.propose(a, now):
            S["understanding"] = None
        else:
            a.on_done = done

    # ---- thinking without speaking --------------------------------------------------------------------------------
    def _flow(self, ch, now):
        us = {u for t, u in self.ch_state[ch]["recent"] if now - t <= 60 and u != BOT}
        return len(us) >= 2

    def _share(self, ch):
        r = self.ch_state[ch]["recent"][-20:]
        return sum(1 for _, u in r if u == BOT) / max(1, len(r))

    def _consider(self, ch, now, kind, target=None, topic=None, research=False, cls="consider"):
        S = self.ch_state[ch]

        def still_open(t):
            if target is not None and target.obs.get("question"):
                return target in S["open_q"]
            return True

        def stale(t):
            return None if still_open(t) else "answered_by_person"

        def thought_done(a, t):
            self.thoughts += 1
            speak, p = self.judge.decide(kind, self._flow(ch, t), t - S["last_post"], self._share(ch))
            if not speak or not still_open(t):
                if topic:
                    self.am.notice(topic, 0.5, t)        # the thought is kept: it feeds the agenda
                it = self.am.agenda.get(topic)
                if it is not None and it.state == "considering":
                    it.state = "ready"                   # not now; try again later
                return
            self.thoughts_spoken += 1
            mem = target is not None and self._knows(target.user)
            if target is None:
                on = [u for u in self.w.online_users(t) if u.id in self.people]
                mem = any(self.people[u.id].get(topic, 0) >= 2 for u in on)
            sp = Activity("participate", ch, t, self._take_unread(ch) + 20, 90, ctx_tokens=self.ch_tok[ch],
                          deadline=t + 120, reason=kind, target=target,
                          cancel_if=lambda tt: stale(tt) or ("conversation_resumed" if target is None and
                                                             self._flow(ch, tt) else None),
                          on_done=self._post_done(ch, "self" if target is None else "contribute", target,
                                                  topic=topic, research=research, uses_memory=mem))
            if self.am.propose(sp, t) and target is None:
                it = self.am.agenda.get(topic)
                if it:
                    it.state, it.shared = "shared", it.shared + 1

        a = Activity(cls, ch, now, self._take_unread(ch) + 20, 32, ctx_tokens=self.ch_tok[ch], reason=kind,
                     target=target, deadline=now + 90, cancel_if=stale, on_done=thought_done)
        self.am.propose(a, now)

    # ---- the activity manager's periodic look around (agenda tick) ------------------------------------------------
    def tick(self, now):
        if now < self.next_t:
            return
        self.next_t = now + self.period
        b, t0 = self.gpu.busy_ms, self._last_busy
        dt = now - t0[1]
        if dt > 0:
            self.busy_ewma = 0.7 * self.busy_ewma + 0.3 * min(1.0, (b - t0[0]) / 1000.0 / dt)
        self._last_busy = (b, now)
        self.am.compute.observe(now, sum(v for k, v in self.gpu.ms_by_kind.items() if k in AUTONOMOUS))
        for ch in self.channels:
            S = self.ch_state[ch]
            # stage A triggers: stuck question (open, no one else spoke for 60 s)
            for q in list(S["open_q"]):
                if now - q.t >= 60 and q.id not in self._considered:
                    self._considered.add(q.id)
                    self._consider(ch, now, "stuck", target=q, topic=q.obs.get("topic"))
            # interesting discussion: a topic the entity likes, busy channel -> think (it will usually stay quiet)
            rec = [x for x in S["recent"] if now - x[0] < 300 and x[1] != BOT]
            if len(rec) >= 8 and now - S["last_interesting"] > 600:
                tops = self._recent_topics(ch, now)
                if tops:
                    top = max(tops, key=lambda t: self.taste[t] * tops[t])
                    if self.taste[top] > 0.7:
                        S["last_interesting"] = now
                        self._consider(ch, now, "interesting", target=None, topic=top)
            if self.unread[ch] >= 60 and S["understanding"] is None and now - S["last_h"] > 30:
                self._maybe_understand_force(ch, now)
        # agenda: unfinished items, spare capacity, opportunities that would not interrupt anyone
        todo = sorted(self.am.unfinished(), key=lambda i: -i.interest)
        if self.appetite > 1:   # a hungrier mind also goes deeper on topics it has already looked into
            todo += sorted((i for i in self.am.agenda.values() if i.state in ("ready", "shared") and i.interest >= 1.0
                            and not getattr(i, "deep", False)), key=lambda i: -i.interest)
        for it in todo[:self.appetite]:
            self._research(it, now)
        taken = set()
        for it in self.am.ready():
            if now - getattr(it, "last_try", -1e9) < 1800:
                continue
            ch = self._quiet_channel_for(it.topic, now)
            if ch and ch not in taken and now - self.ch_state[ch].get("last_init", -1e9) > 600:
                taken.add(ch)                         # one idea at a time per channel
                self.ch_state[ch]["last_init"] = now
                it.state, it.last_try = "considering", now
                self._consider(ch, now, "agenda", topic=it.topic, research=True, cls="initiative")
        # consolidation, hourly, in the background
        if now - self.last_cons >= 3600:
            self.last_cons = now
            for ch in self.channels:
                S = self.ch_state[ch]
                if S["since_cons"] >= 800:
                    S["since_cons"] = 0
                    self.am.propose(Activity("consolidate", "mem:" + ch, now, 600, 150, reason="hourly"), now)

    def _recent_topics(self, ch, now):
        tops = {}
        for m in self.w.log[ch][-20:]:
            if m.user != BOT and now - m.t < 300 and m.obs.get("topic"):
                tops[m.obs["topic"]] = tops.get(m.obs["topic"], 0) + 1
        return tops

    def _maybe_understand_force(self, ch, now):
        u = self.unread[ch]
        self.unread[ch] = max(u, 120)
        extra = self.unread[ch] - u
        self._maybe_understand(ch, now)
        self.unread[ch] = max(0, self.unread[ch] - extra)

    def _research(self, it, now):
        prev = it.state

        def done(a, t, it=it):
            it.deep = False
            it.state = "ready" if prev in ("noticed", "researching") else (prev if it.state == "researching" else it.state)
            it.done_t = t
            it.interest *= 0.3          # satisfied for now; renewed attention can reopen it
            self.research_tok += 600
            self.research_rounds[it.topic] = self.research_rounds.get(it.topic, 0) + 1
        a = Activity("research", "res:" + it.topic, now, 1200, 600, reason="agenda:" + it.topic, on_done=done)
        if self.am.propose(a, now):
            it.deep = True
            if prev == "noticed":
                it.state = "researching"

    def _quiet_channel_for(self, topic, now):
        on = [u for u in self.w.online_users(now) if u.id in self.people and self.people[u.id].get(topic, 0) >= 1]
        if len(on) < 2:
            return None
        best = None
        for ch in self.channels:
            S = self.ch_state[ch]
            if now - S["last_h"] < 900 or now - S["last_post"] < 1800:
                continue
            score = (topic in topics_of(ch)) * 2 + (ch == "general")
            if best is None or score > best[0]:
                best = (score, ch)
        return best[1] if best else None
