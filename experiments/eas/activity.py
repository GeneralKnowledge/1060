"""Entity Activity Scheduling (EAS): the activity manager between the persistent entity and the inference scheduler.

    entity (identity, goals, memory, social awareness)   -> decides WHAT it wants to do
    activity manager (this module)                       -> turns wants and events into ACTIVITIES, keeps the agenda,
                                                            applies conversational budgets and spare-capacity gates
    inference scheduler (scheduler thread, step 3)       -> decides HOW compute is used (priority, pausing, HRRN)
    engine (shared weights, agents, DeltaNet states, KV)

An Activity is a unit of the entity's own work. It always says what its output is ('post', 'thought', 'memory',
'action'), so that thinking and speaking are separate decisions: a 'thought' never reaches the chat by itself; only
a later 'post' activity, created after the social judge says yes, does.

to_request() is the contract with the scheduler: the request fields serve.py would receive. Fields marked (step 3)
do not exist in serve.py yet; they are what the scheduler thread's step 3 is adding ("priority": "background").
"""
from dataclasses import dataclass, field
import itertools
import random

# Activity classes: starting priorities from the user's table (lower = more urgent). Not rigid: deadline pressure
# and escalation move an activity up (a moderation emergency outranks an ordinary question).
CLASSES = {
    #  class          prio  interactive  pausable  default output
    "direct":        (0,    True,        False,    "post"),     # direct human interaction
    "moderation":    (1,    True,        False,    "post"),     # moderation and community events
    "community":     (1,    True,        False,    "post"),     # welcomes, room management
    "participate":   (1,    True,        False,    "post"),     # speaking in an active conversation (after judge)
    "mention":       (1,    True,        False,    "post"),     # a light reply to a casual @mention (no question)
    "consider":      (1,    True,        True,     "thought"),  # thinking about whether to say something
    "understand":    (2,    False,       True,     "memory"),   # conversation understanding: continuous, light
    "initiative":    (2,    False,       True,     "thought"),  # considering its own agenda items
    "consolidate":   (3,    False,       True,     "memory"),   # memory consolidation
    "research":      (4,    False,       True,     "memory"),   # self-directed research: opportunistic
}
INTERACTIVE_BELOW = 2

_ids = itertools.count(1)


@dataclass
class Activity:
    cls: str
    key: str                    # state key: which resident conversation / memory / research state it extends
    created: float
    new_tokens: int             # tokens to feed (only these if the state is resident)
    max_tokens: int             # tokens to generate
    ctx_tokens: int = 0         # tokens to rebuild if the state is not resident
    deadline: float = None      # absolute time; None = no deadline
    output: str = None          # post | thought | memory | action
    reason: str = ""            # the trigger, for the log and the dashboard
    target: object = None       # the message / item it is about
    prio: float = None          # override (escalation); default from CLASSES
    cancel_if: object = None    # callable(now) -> reason str (or True) when the activity has lost its point, else None
    on_done: object = None      # callable(activity, now)
    meta: dict = field(default_factory=dict)
    id: int = field(default_factory=lambda: next(_ids))

    def __post_init__(self):
        p, _, _, out = CLASSES[self.cls]
        if self.prio is None:
            self.prio = p
        if self.output is None:
            self.output = out

    @property
    def interactive(self):
        return self.prio < INTERACTIVE_BELOW

    @property
    def pausable(self):
        return CLASSES[self.cls][2] and not self.interactive

    def est_gpu_ms(self, resident=True, cost=None):
        """Predicted GPU time alone on the GPU (scheduler cost table; the scheduler thread's S(w) will refine it)."""
        pf = self.new_tokens + (0 if resident else self.ctx_tokens)
        return pf * 3.4 + self.max_tokens * 17.5

    def to_request(self, now):
        """The scheduler request (serve.py JSON body + EAS fields)."""
        return {
            "messages": "<built by the entity from its state + new tokens>",
            "max_tokens": self.max_tokens,
            "conversation": self.key,                       # slot affinity: reuse resident state (exists: LCP slot pick)
            "priority": "interactive" if self.interactive else "background",   # (step 3)
            "class": self.cls,                              # (step 3) for per-class telemetry
            "rank": self.prio,                              # (step 3) order within a priority
            "deadline_ms": None if self.deadline is None else int((self.deadline - now) * 1000),   # (step 3)
            "pausable": self.pausable,                      # (step 3) may be left out of passes, state kept
            "est_prompt": self.new_tokens, "est_rebuild": self.ctx_tokens,
            "cancel": f"eas:{self.id}",                     # ASTOP handle: the manager cancels when cancel_if fires
        }


@dataclass
class AgendaItem:
    topic: str
    interest: float
    state: str = "noticed"      # noticed -> researching -> ready -> shared (-> revisit)
    created: float = 0.0
    done_t: float = None
    shared: int = 0
    engaged: int = 0


class SocialJudge:
    """Stage B of the speak decision: score an opportunity, then apply controlled randomness. A stand-in for the
    shared-chat thread's social decision engine (same inputs and output), so the experiment can swap it in.
    Probabilities follow the user's illustrative table; modifiers implement flow, cooldown and budget."""

    BASE = {"direct": 0.9, "stuck": 0.5, "interesting": 0.15, "ordinary": 0.03, "burst": 0.0, "agenda": 0.5}

    def __init__(self, rng, cooldown=300.0, max_share=0.2, scale=1.0):
        self.rng = rng
        self.scale = scale          # multiplies every unprompted speaking probability (participation sweep)
        self.cooldown = cooldown
        self.max_share = max_share

    def decide(self, kind, flow_active, since_last_post, bot_share, confidence=1.0):
        p = self.BASE.get(kind, 0.03) * confidence
        if kind != "direct":
            p = min(1.0, p * self.scale)
            if flow_active:
                p *= 0.2            # people are talking to each other: defer
            if since_last_post < self.cooldown:
                p *= 0.2            # conversational budget: cooldown
            if bot_share > self.max_share:
                p = 0.0             # soft cap on how much of the conversation it occupies
        return self.rng.random() < p, p


AUTONOMOUS = ("research", "initiative", "consolidate")   # work nobody asked for: the compute budget's scope
UNPROMPTED = ("participate", "initiative")                  # speaking nobody asked for: the conversational budget


class ConversationalBudget:
    """How often and how much the entity participates unprompted. Counts posts, not compute."""

    def __init__(self, per_hour=6):
        self.per_hour = per_hour
        self.posts = []

    def allows(self, now):
        return len([t for t in self.posts if now - t < 3600]) < self.per_hour

    def spend(self, now):
        self.posts.append(now)

    def usage(self, now, span):
        return len(self.posts) / max(1e-9, span / 3600.0)


class ComputeBudget:
    """How much GPU the entity may spend on work nobody asked for (research, initiative, consolidation), as a share
    of wall time, measured from the scheduler's per-class telemetry. Separate from the conversational budget: the
    entity can be computationally busy while socially quiet, or socially active without expensive research."""

    def __init__(self, share=0.3):
        self.share = share
        self.ewma = 0.0
        self.total_ms = 0.0
        self._last = None

    def observe(self, now, autonomous_ms):
        if self._last is not None and now > self._last[0]:
            used = (autonomous_ms - self._last[1]) / 1000.0 / (now - self._last[0])
            self.ewma = 0.8 * self.ewma + 0.2 * min(1.0, used)
        self._last = (now, autonomous_ms)
        self.total_ms = autonomous_ms

    def allows(self):
        return self.ewma < self.share


class ActivityManager:
    """Owns the entity's activity queue, its agenda and its two budgets. Hands activities to a scheduler adapter
    (`submit(activity)` / `cancel(activity)`), which the simulation implements with gpu_sim and the real system with
    serve.py requests."""

    def __init__(self, scheduler, rng=None, spare_busy=0.55, max_unprompted_per_hour=6, research_slots=1,
                 compute_share=0.3):
        self.sched = scheduler
        self.rng = rng or random.Random(0)
        self.live = {}                 # id -> Activity (submitted, not finished)
        self.agenda = {}               # topic -> AgendaItem
        self.spare_busy = spare_busy
        self.research_slots = research_slots
        self.talk = ConversationalBudget(max_unprompted_per_hour)
        self.compute = ComputeBudget(compute_share)
        self.log = []                  # (t, event, cls, reason)
        self.counts = {}

    def _count(self, k):
        self.counts[k] = self.counts.get(k, 0) + 1

    # ---- proposals ---------------------------------------------------------------------------------------------
    def propose(self, a, now):
        """Accept or refuse an activity. Refusals are first-class: they are decisions, not errors."""
        if a.output == "post" and a.cls in UNPROMPTED and not self.talk.allows(now):
            self._count("refused_talk_budget")
            return False
        if a.cls in AUTONOMOUS and a.output != "post" and not self.compute.allows():
            self._count("refused_compute_budget")
            return False
        if a.cls == "research":
            running = sum(1 for x in self.live.values() if x.cls == "research")
            if running >= self.research_slots or not self.spare(now):
                self._count("refused_capacity")
                return False
        self.live[a.id] = a
        self._count("submitted_" + a.cls)
        self.log.append((now, "submit", a.cls, a.reason))
        self.sched.submit(a, now)
        return True

    def check_cancel(self, a, now):
        """Ask the activity's own cancel condition; returns the reason (str) or None. Callers need no observer types."""
        if a.cancel_if is None:
            return None
        r = a.cancel_if(now)
        if not r:
            return None
        return r if isinstance(r, str) else "cancelled"

    def finished(self, a, now, cancelled=False, reason=None):
        self.live.pop(a.id, None)
        self._count(("cancelled_" if cancelled else "done_") + a.cls)
        if cancelled:
            self.log.append((now, "cancel", a.cls, reason or "cancelled"))
        if not cancelled and a.output == "post" and a.cls in UNPROMPTED:
            self.talk.spend(now)

    def spare(self, now):
        """Is there spare compute? Scheduler telemetry (ATEL busy share) + no interactive work waiting."""
        return self.sched.busy_share(now) < self.spare_busy and not self.sched.interactive_waiting()

    # ---- agenda --------------------------------------------------------------------------------------------------
    def notice(self, topic, weight, now, threshold=6.0):
        it = self.agenda.get(topic)
        if it is None:
            it = self.agenda[topic] = AgendaItem(topic, 0.0, created=now)
        it.interest += weight
        if it.state == "shared" and it.interest > threshold * (2 + it.shared):
            it.state = "noticed"           # revisit: there is more to find out
        return it

    def unfinished(self, threshold=6.0):
        return [i for i in self.agenda.values() if i.state == "noticed" and i.interest >= threshold]

    def ready(self):
        return [i for i in self.agenda.values() if i.state == "ready"]
