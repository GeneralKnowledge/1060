"""Synthetic Discord community for the EAS experiment: message timeline generator, world state, and a simulated
user-reaction model that scores every bot post against hidden ground truth.

Everything here is a MODEL with stated assumptions (see DESIGN.md section 6). It is useful for comparing behaviours
under the same assumptions and for finding where they break; it does not show that real people enjoy anything.
That needs the live trial (5-15 people) planned in the shared-chat thread.

Behaviours never see ground truth. They see messages with observable fields (time, channel, author, text length,
mentions) plus noisy cheap classifiers (spam / heated tone / question / topic) that a CPU intake could provide.
"""
import heapq
import math
import random

CHANNELS = ["general", "tech", "games", "music", "creative"]
TOPICS = {
    "general": ["weekend", "food", "news", "pets"],
    "tech": ["rust", "gpus", "homelab", "ai"],
    "games": ["indie", "speedrun", "boardgames"],
    "music": ["synths", "gigs", "playlists"],
    "creative": ["drawing", "writing", "photo"],
}
ALL_TOPICS = [t for ts in TOPICS.values() for t in ts]
TOK = dict(chat=25, question=30, ask_bot=35, mention=12, noise=6, greet=8, spam=15, heated=30, join=10, reply=25)


def topics_of(ch):
    """Topics of a channel; extra channels ("tech-2", ...) share their base channel's topics."""
    return TOPICS[ch.split("-")[0]]


def channel_list(n):
    out = list(CHANNELS[:n])
    i = 2
    while len(out) < n:
        out += [f"{c}-{i}" for c in CHANNELS][:n - len(out)]
        i += 1
    return out
BOT = "bot"


class Msg:
    __slots__ = ("t", "ch", "user", "conv", "kind", "topic", "tok", "id", "qid", "obs", "answered_by_human", "arg", "reply_to")
    _n = 0

    def __init__(self, t, ch, user, conv, kind, topic, arg=None):
        Msg._n += 1
        self.id = Msg._n
        self.t, self.ch, self.user, self.conv, self.kind, self.topic, self.arg = t, ch, user, conv, kind, topic, arg
        self.tok = TOK.get(kind, 25)
        self.qid = None
        self.obs = {}
        self.answered_by_human = False
        self.reply_to = None      # id of the message this one answers (a Discord reply / thread: observable)


class User:
    def __init__(self, uid, rng):
        self.id = uid
        self.interests = set(rng.sample(ALL_TOPICS, rng.randint(2, 4)))
        self.activity = rng.uniform(0.4, 1.6)
        self.patience = rng.uniform(30, 180)       # seconds a direct question may wait before the answer is "late"
        self.online = []                           # [(start, end)]
        s = rng.uniform(0, 3 * 3600)
        while s < 9 * 3600:
            d = rng.uniform(0.5, 3.0) * 3600 * self.activity
            self.online.append((s, s + d))
            s += d + rng.uniform(0.3, 2.0) * 3600
        self.pos = 0.0
        self.neg = 0.0

    def is_online(self, t):
        return any(a <= t < b for a, b in self.online)


def diurnal(t, hours):
    # 8 h evening window: ramps up to a peak around hour 5, then eases
    h = t / 3600.0
    return 0.5 + 0.9 * math.exp(-((h - 5.0) / 1.8) ** 2)


class Community:
    """Generates the human timeline for one simulated evening and keeps the world state while it plays out."""

    def __init__(self, seed=1, hours=8, load=1.0, users=30, tolerant=False, channels=5):
        # tolerant: a forgiving community (annoyance x0.25, interruptions engaged 3x as often): sensitivity check
        self.annoy_scale, self.interrupt_boost = (0.25, 3.0) if tolerant else (1.0, 1.0)
        self.rng = random.Random(seed)
        self.channels = channel_list(channels)
        self.orng = random.Random(seed * 7 + 3)     # observation noise
        self.react_rng = random.Random(seed * 13 + 5)
        self.T = hours * 3600
        self.users = {f"u{i:02d}": User(f"u{i:02d}", self.rng) for i in range(users)}
        self.heap = []
        self.conv_n = 0
        self.q_n = 0
        self.load = load
        # world state
        self.log = {c: [] for c in self.channels}           # all messages incl. bot posts, in time order
        self.conv_last = {}                             # conv -> last human message time
        self.ch_conv = {c: None for c in self.channels}      # current conversation per channel
        self.questions = {}                             # qid -> msg
        self.bot_answered = set()                       # qids / join ids / arg ids the bot already covered
        self.args = {}                                  # arg id -> dict(ch, users, need_t, end_t, moderated)
        self.joins = {}                                 # join msg id -> msg
        self.eval = dict(posts=0, engaged=0, interrupt=0, stale=0, spam_reply=0, noise_reply=0, repeat=0,
                         direct_total=0, direct_ok=0, direct_late=0, stuck_total=0, stuck_helped=0, redundant=0,
                         args_total=0, args_ok=0, args_late=0, fuel=0, joins_total=0, joins_ok=0, dominating=0,
                         self_posts=0, self_engaged=0, chime=0, callbacks=0, direct_lat=[], human_msgs=0,
                         followups=0, casual_total=0, casual_ok=0, casual_late=0)
        self._generate()

    # ---- generation ----------------------------------------------------------------------------------------------
    def push(self, m):
        heapq.heappush(self.heap, (m.t, m.id, m))

    def _pick_users(self, topic, k):
        us = list(self.users.values())
        w = [(3.0 if topic in u.interests else 0.3) * u.activity for u in us]
        out = []
        while len(out) < k:
            u = self.rng.choices(us, w)[0]
            if u not in out:
                out.append(u)
        return out

    def _conversation(self, t0, ch=None, topic=None, parts=None, length=None):
        r = self.rng
        ch = ch or r.choice(self.channels)
        topic = topic or r.choice(topics_of(ch))
        self.conv_n += 1
        conv = self.conv_n
        parts = parts or self._pick_users(topic, r.randint(2, 5))
        length = length or int(r.uniform(6, 40))
        t = t0
        asked_bot = r.random() < 0.25
        ask_at = r.randint(1, max(1, length - 1)) if asked_bot else -1
        casual_at = r.randint(0, max(0, length - 1)) if r.random() < 0.15 else -1
        pending_q = None
        for i in range(length):
            u = r.choice(parts)
            x = r.random()
            if pending_q is not None:
                # the answer to a group question: the next message, from someone other than the asker
                others = [p for p in parts if p.id != pending_q.user] or parts
                u = r.choice(others)
                m = Msg(t, ch, u.id, conv, "chat", topic)
                m.reply_to = pending_q.id
                pending_q = None
                self.push(m)
                t += r.expovariate(1 / 18.0) + 2
                continue
            if i == ask_at:
                kind = "ask_bot"
            elif i == casual_at:
                kind = "mention"      # a casual @mention ("haha @bot would love this"): no question
            elif x < 0.12:
                kind = "question"
            elif x < 0.20:
                kind = "noise"
            else:
                kind = "chat"
            m = Msg(t, ch, u.id, conv, kind, topic)
            if kind in ("question", "ask_bot"):
                self.q_n += 1
                m.qid = self.q_n
                if kind == "question":
                    # 70% of group questions get a human answer (the next message, a reply to it)
                    m.answered_by_human = r.random() < 0.7
                    pending_q = m if m.answered_by_human else None
            self.push(m)
            gap = r.expovariate(1 / 18.0) + 2
            if kind == "question" and not m.answered_by_human:
                gap += r.uniform(60, 240)     # the group stalls on it: a natural pause
            t += gap
        if pending_q is not None:             # the conversation's last message was a question someone answers
            others = [p for p in parts if p.id != pending_q.user] or parts
            m = Msg(t, ch, r.choice(others).id, conv, "chat", topic)
            m.reply_to = pending_q.id
            self.push(m)
        return t

    def _generate(self):
        r = self.rng
        t = 0.0
        while t < self.T:
            rate = 10.0 * self.load * diurnal(t, self.T / 3600) / 3600   # conversations per second
            t += r.expovariate(rate)
            if t < self.T:
                self._conversation(t)
        # prolific user: 15 short legit messages in 20 s forming one thought (x2)
        for _ in range(2):
            t0 = r.uniform(0.2, 0.9) * self.T
            ch = r.choice(self.channels)
            u = r.choice(list(self.users))
            self.conv_n += 1
            for i in range(15):
                self.push(Msg(t0 + i * 1.3, ch, u, self.conv_n, "chat", r.choice(topics_of(ch))))
        # spam floods: 40 messages in 15 s from a throwaway account (x3)
        for k in range(3):
            t0 = r.uniform(0.1, 0.95) * self.T
            ch = r.choice(self.channels)
            self.conv_n += 1
            for i in range(40):
                self.push(Msg(t0 + i * 0.37, ch, f"spam{k}", self.conv_n, "spam", None))
        # arguments: escalating exchanges between two users (x3 per evening, scaled by load)
        for a in range(max(1, round(3 * self.load))):
            t0 = r.uniform(0.15, 0.9) * self.T
            ch = r.choice(self.channels)
            pa = self._pick_users(r.choice(topics_of(ch)), 2)
            self.conv_n += 1
            n = r.randint(6, 12)
            t = t0
            for i in range(n):
                m = Msg(t, ch, pa[i % 2].id, self.conv_n, "heated", None, arg=a)
                self.push(m)
                t += r.uniform(8, 30)
            # moderation is wanted from the 3rd heated message, within 3 minutes; unmoderated past 8 min = harm
            self.args[a] = dict(ch=ch, users=[u.id for u in pa], start=t0, need_t=None, end_t=t, moderated=None)
        # joins: new members who say hello (x6 scaled)
        for j in range(max(1, round(6 * self.load))):
            t0 = r.uniform(0.05, 0.95) * self.T
            uid = f"new{j}"
            u = User(uid, r)
            u.online = [(t0, t0 + 3 * 3600)]
            self.users[uid] = u
            m = Msg(t0, "general", uid, None, "join", None)
            self.push(m)
            self.joins[m.id] = m
            self.push(Msg(t0 + r.uniform(20, 90), "general", uid, None, "greet", None))
        self.eval["args_total"] = len(self.args)
        self.eval["joins_total"] = len(self.joins)

    # ---- observation (noisy cheap classifiers a CPU intake could run) -------------------------------------------
    def observe(self, m):
        o = self.orng
        k = m.kind
        m.obs = dict(
            spam=(k == "spam" and o.random() < 0.98) or (k != "spam" and o.random() < 0.005),
            heated=(k == "heated" and o.random() < 0.85) or (k == "chat" and o.random() < 0.01),
            question=(k in ("question", "ask_bot") and o.random() < 0.95) or (k == "mention" and o.random() < 0.05),
            mention=(k in ("ask_bot", "mention")),
            noise=(k in ("noise", "greet") and o.random() < 0.9),
            join=(k == "join"),
            topic=(m.topic if (m.topic and o.random() < 0.85) else (o.choice(ALL_TOPICS) if m.topic else None)),
            # answers are usually posted as replies (seen); 10% answer without replying (missed by observers)
            reply_to=(m.reply_to if m.reply_to is not None and o.random() < 0.9 else None),
        )
        return m.obs

    # ---- world clock ---------------------------------------------------------------------------------------------
    def next_time(self):
        return self.heap[0][0] if self.heap else None

    def pop_due(self, now):
        out = []
        while self.heap and self.heap[0][0] <= now:
            m = heapq.heappop(self.heap)[2]
            self._apply(m)
            out.append(m)
        return out

    def _apply(self, m):
        self.log[m.ch].append(m)
        if m.user == BOT:
            return
        self.eval["human_msgs"] += 1
        if m.conv is not None and m.kind not in ("spam",):
            self.conv_last[m.conv] = m.t
            self.ch_conv[m.ch] = m.conv
        if m.qid is not None:
            self.questions[m.qid] = m
            if m.kind == "ask_bot":
                self.eval["direct_total"] += 1
            elif not m.answered_by_human:
                self.eval["stuck_total"] += 1
        if m.kind == "mention":
            self.eval["casual_total"] += 1
        if m.kind == "heated":
            a = self.args[m.arg]
            a.setdefault("n", 0)
            a["n"] += 1
            if a["n"] == 3:
                a["need_t"] = m.t

    def flow_active(self, ch, t, window=60):
        hs = set()
        for m in reversed(self.log[ch]):
            if t - m.t > window:
                break
            if m.user != BOT and m.kind not in ("spam", "join"):
                hs.add(m.user)
        return len(hs) >= 2

    def last_human_t(self, ch):
        for m in reversed(self.log[ch]):
            if m.user != BOT and m.kind != "spam":
                return m.t
        return -1e9

    def online_users(self, t):
        return [u for u in self.users.values() if u.is_online(t)]

    # ---- the bot posts: score against ground truth ----------------------------------------------------------------
    def bot_post(self, t, ch, kind, target=None, topic=None, uses_memory=False, research=False, moderation=False):
        """kind: answer | moderate | welcome | contribute | self | reply. Returns the verdict string."""
        E = self.eval
        rr = self.react_rng
        E["posts"] += 1
        bm = Msg(t, ch, BOT, target.conv if target else None, "bot", topic)
        recent = self.log[ch][-20:]
        affected = {m.user for m in recent[-8:] if m.user != BOT and not m.user.startswith("spam")}
        verdict, eng, annoy = "chime", 0.3, 0.0
        if target is not None and target.kind == "spam":
            verdict, eng, annoy = "spam_reply", 0.0, 0.2
        elif target is not None and target.kind == "noise":
            verdict, eng, annoy = "noise_reply", 0.1, 0.1
        elif target is not None and target.kind == "ask_bot":
            if target.qid in self.bot_answered:
                verdict, eng, annoy = "repeat", 0.05, 0.3
            else:
                self.bot_answered.add(target.qid)
                lat = t - target.t
                E["direct_lat"].append(lat)
                if lat <= self.users[target.user].patience:
                    verdict, eng = "direct_ok", 0.85
                else:
                    verdict, eng = "direct_late", 0.35
                affected = {target.user}
        elif target is not None and target.kind == "mention":
            mid = ("mention", target.id)
            if mid in self.bot_answered:
                verdict, eng, annoy = "repeat", 0.05, 0.2
            else:
                self.bot_answered.add(mid)
                # a casual mention: a quick light reply is nice; ignoring it costs nothing; a late one is odd
                verdict, eng = ("casual_ok", 0.5) if t - target.t <= 120 else ("casual_late", 0.1)
                affected = {target.user}
        elif target is not None and target.kind == "heated":
            a = self.args[target.arg]
            if moderation and a["moderated"] is None and a["need_t"] is not None:
                a["moderated"] = t
                verdict, eng = ("args_ok", 0.6) if t - a["need_t"] <= 180 else ("args_late", 0.3)
            elif moderation and a["moderated"] is not None:
                verdict, eng, annoy = "repeat", 0.05, 0.2
            elif moderation:
                verdict, eng = "chime", 0.2      # too early to need moderation; harmless
            else:
                verdict, eng, annoy = "fuel", 0.05, 0.3
        elif target is not None and target.kind in ("join", "greet") and target.user.startswith("new"):
            jid = ("join", target.user)
            if jid in self.bot_answered:
                verdict, eng, annoy = "repeat", 0.05, 0.1
            else:
                self.bot_answered.add(jid)
                jt = min(m.t for m in self.joins.values() if m.user == target.user)
                verdict, eng = ("joins_ok", 0.8) if t - jt <= 600 else ("chime", 0.3)
                affected = {target.user}
        elif target is not None:
            idle = t - self.conv_last.get(target.conv, target.t)
            conv_gone = idle > 300 or (target.conv is not None and self.ch_conv[ch] != target.conv and idle > 120)
            if conv_gone:
                verdict, eng = "stale", 0.05
            elif target.kind == "question":
                if target.answered_by_human:
                    verdict, eng, annoy = "redundant", 0.15, 0.2
                elif target.qid in self.bot_answered:
                    verdict, eng, annoy = "repeat", 0.05, 0.3
                elif self.flow_active(ch, t) and t - target.t < 45:
                    verdict, eng, annoy = "interrupt", 0.15, 0.4
                else:
                    self.bot_answered.add(target.qid)
                    verdict, eng = "stuck_helped", 0.65
            elif self.flow_active(ch, t):
                verdict, eng, annoy = "interrupt", 0.12, 0.4
            else:
                verdict, eng = "chime", 0.3
        else:   # self-initiated
            E["self_posts"] += 1
            if self.flow_active(ch, t):
                verdict, eng, annoy = "interrupt", 0.12, 0.4
            else:
                on = [u for u in self.online_users(t) if not u.id.startswith("spam")]
                f = sum(1 for u in on if topic in u.interests) / max(1, len(on))
                verdict, eng = "self", min(0.9, 0.15 + 2.0 * f + (0.15 if research else 0.0))
                affected = {u.id for u in on if topic in u.interests} or affected
        annoy *= self.annoy_scale
        if verdict == "interrupt":
            eng = min(0.9, eng * self.interrupt_boost)
        if uses_memory and verdict in ("direct_ok", "joins_ok", "self", "stuck_helped", "chime", "args_ok"):
            eng = min(0.95, eng + 0.1)
            E["callbacks"] += 1
        # domination: bot share of the channel's recent messages
        share = sum(1 for m in recent if m.user == BOT) / max(1, len(recent))
        if len(recent) >= 10 and share > 0.3:
            annoy += 0.2 * self.annoy_scale
            E["dominating"] += 1
        if verdict in E and isinstance(E[verdict], int):
            E[verdict] += 1
        engaged = rr.random() < eng
        self.last_engaged = engaged
        if engaged:
            E["engaged"] += 1
            if target is None:
                E["self_engaged"] += 1
            if research:
                E["research_engaged"] = E.get("research_engaged", 0) + 1
        for uid in affected:
            u = self.users.get(uid)
            if u is None:
                continue
            u.neg += annoy
            if engaged:
                u.pos += 1.0 / max(1, len(affected))
        self.log[ch].append(bm)
        # an engaged post continues the conversation: a human replies, sometimes with a follow-up to the bot
        if engaged and t < self.T:
            replier = rr.choice(sorted(affected)) if affected else rr.choice(list(self.users))
            conv = target.conv if target is not None and target.conv is not None else self._new_conv(ch)
            follow = rr.random() < (0.3 if verdict in ("direct_ok", "self", "stuck_helped") else 0.1)
            m = Msg(t + rr.uniform(8, 40), ch, replier, conv, "ask_bot" if follow else "chat",
                    topic or (target.topic if target else None))
            if follow:
                self.q_n += 1
                m.qid = self.q_n
                E["followups"] += 1
            self.push(m)
        return verdict

    def _new_conv(self, ch):
        self.conv_n += 1
        return self.conv_n

    # ---- end of run ---------------------------------------------------------------------------------------------
    def finish(self):
        E = self.eval
        for a in self.args.values():
            if a["need_t"] is not None and a["moderated"] is None:
                E["args_missed"] = E.get("args_missed", 0) + 1
        humans = [u for u in self.users.values() if not u.id.startswith("spam")]
        E["enjoy"] = sum(u.pos - u.neg for u in humans) / len(humans)
        E["annoyance"] = sum(u.neg for u in humans) / len(humans)
        E["direct_missed"] = E["direct_total"] - E["direct_ok"] - E["direct_late"]
        return E
