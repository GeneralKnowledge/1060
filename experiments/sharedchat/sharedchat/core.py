"""Shared types and cheap text helpers (stdlib only, no model)."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

AI_NAME = "ai"

STOP = set("""a an the and or but if then so to of in on at for with from by as is are was were be been being am
i you he she it we they me him her us them my your his its our their this that these those there here what which who
whom whose when where why how do does did done doing have has had having can could will would shall should may might
must not no yes ok okay just like really very too also only about into over than more most some any all each both
up down out off again still even yeah yep nah lol haha hahaha lmao omg u ur im i'm it's that's don't dont can't cant
isn't wasn't didn't doesn't won't you're we're they're i've i'll i'd let's gonna wanna got get gets go going went one
well oh hey hi hello thanks thank right sure think know want need make makes made thing things something anything
anyone someone everyone way much many lot bit maybe actually pretty kinda sort guess mean say said tell
whats what's always never bring fine objectively time early best better cheap first good great new next last today
tonight people part real every half works finally literally same sure seriously idea honestly tbh imo come came
day days week thanks look looks feel feels into best worse worst everything nothing probably""".split())

WORD = re.compile(r"[a-z0-9][a-z0-9'+#.-]*[a-z0-9+#]|[a-z0-9]")
MENTION = re.compile(r"@([a-z0-9_]+)")
QWORDS = ("what", "why", "how", "when", "where", "who", "which", "does", "do ", "is ", "are ", "can ", "could ",
          "should ", "would ", "will ", "anyone", "any idea", "any ideas")
UNSURE = ("idk", "not sure", "no idea", "dunno", "no clue", "confused", "i don't know", "i dont know", "beats me",
          "no one knows", "hmm", "stuck", "doesn't work", "didnt work", "didn't work", "still broken", "same error")
LOW_INFO = re.compile(r"^(?:[\W_]*|(?:lol|lmao|haha+|hah|ha|hi+|hey+|hello|yo|sup|gm|gn|ok|okay|k|kk|ya|yeah|yep|nice|"
                      r"cool|wow|true|same|\+1|gg|brb|back|bye|cya|ty|thx|np|rip|xd|oof|mood|lmfao|rofl|nope|yes|no)"
                      r"[\s!.?]*)+$", re.I)
SUMMARY_CUES = ("what did i miss", "catch me up", "tldr", "tl;dr", "recap", "summary", "summarise", "summarize",
                "what are you guys talking about", "what's going on", "whats going on")


def words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def keywords(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOP and len(w) > 2 and not w.startswith("@")]


def jaccard(a, b) -> float:
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a and b else 0.0


def is_question(text: str) -> bool:
    t = MENTION.sub("", text.strip().lower()).strip(" ,:")
    return t.endswith("?") or bool(re.search(r"\?\s", t)) or any(t.startswith(q) for q in QWORDS) or " anyone know" in t


def is_low_info(text: str) -> bool:
    return bool(LOW_INFO.match(text.strip())) or not keywords(text) and len(text) < 25


def mentions_ai(text: str, name: str = AI_NAME) -> bool:
    t = text.lower()
    return f"@{name}" in t or bool(re.search(rf"\b(the|our|you,?) {name}\b|\b(the|our) bot\b", t)) and "?" in t or bool(re.search(rf"\b(hey|hi|yo|ok|so|ask|asks|asked|thanks|thank you)?,?\s*{name}\b[,:?]", t)) \
        or t.startswith(f"{name},") or t.startswith(f"{name}:")


@dataclass
class Message:
    """One incoming platform event. `eid` is the transport id (a redelivery repeats it)."""
    eid: str
    t: float                      # seconds
    user: str
    text: str
    kind: str = "msg"             # msg | reaction | join
    reply_to: str | None = None   # eid of the message replied to
    labels: dict = field(default_factory=dict)   # ground truth from the trace (never read by the agent)

    @property
    def is_ai(self) -> bool:
        return self.user == AI_NAME


@dataclass
class Event:
    """A flushed burst: what the observer and the decision engine see, once per burst."""
    t: float
    messages: list          # Message objects kept (deduplicated)
    dropped: dict           # reason -> count (transport dup, repeat spam, rate-limited, low info)
    tick: bool = False      # a pause tick (no new messages) rather than a burst
