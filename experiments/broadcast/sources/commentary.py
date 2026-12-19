"""Bonsai commentary: a small Bonsai (on the CPU, user's choice 2026-12-19) writes one line about what just
happened on air, at most every `every_s` seconds and only when something new happened.

Commentary is opinion, not measurement, and the studio labels it that way ("BONSAI COMMENTARY · AI-generated").
Rules this source enforces before a line goes on air:
  * it is written only from the feed items it was given (their seqs travel with the line as its ref);
  * every number in the line must appear in those items (a line that invents a figure is dropped, and counted);
  * so must every outcome word (checkmate, wins, draw, verified, failed, faster, ...): a small model happily
    announces a checkmate that never happened, so such a line is dropped too;
  * replay and archive items are marked as such in the prompt, and a line about them must not call them live;
  * one sentence, at most 30 words; reasoning blocks (<think>) are removed.
Commentary is not activity: it never puts the studio on air or keeps it there.
"""
from __future__ import annotations

import re
import time

import events as E
from sources import Source, get_json

NUM = re.compile(r"\d+(?:[.,]\d+)?")
SYSTEM = ("You are Bonsai, a small AI model, commentating live on your own laboratory's broadcast for viewers. "
          "Write ONE short sentence (under 30 words) reacting to the events below: what is interesting, surprising "
          "or at stake. Use only facts in the events. Do not invent numbers, names or results. If an event is marked "
          "ARCHIVE or REPLAY, say it is from earlier, never that it is happening now. No hashtags, no emoji.")


# words that state an outcome: a line may use one only if the events it was given use it too
CLAIMS = ("checkmate", "mate", "wins", "won", "win", "loses", "lost", "resign", "resigns", "draw", "stalemate",
          "verified", "failed", "fails", "passed", "solved", "crashed", "record", "breakthrough", "faster", "slower",
          "beats", "beat", "finished", "complete", "completed")


def claim_words(s):
    w = set(re.findall(r"[a-z]+", s.lower()))
    return {c for c in CLAIMS if c in w}


def numbers(s):
    return {n.replace(",", "") for n in NUM.findall(s)}


def clean(text):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = text.replace("<think>", "").strip().strip('"').strip()
    text = " ".join(text.split())
    m = re.match(r"(.+?[.!?])(\s|$)", text)
    return m.group(1) if m else text


class CommentarySource(Source):
    name = "commentary"
    interval = 5.0

    def __init__(self, hub, url, model="bonsai-small", every_s=45.0, max_items=8):
        super().__init__(hub)
        self.url, self.model, self.every_s, self.max_items = url.rstrip("/"), model, every_s, max_items
        self.last_seq, self.last_at = 0, 0.0
        self.dropped = self.written = 0

    def poll(self):
        if time.time() - self.last_at < self.every_s:
            return
        st = self.hub.state()
        items = [f for f in reversed(st["feed"]) if f["seq"] > self.last_seq and f["source"] != "commentary"]
        if not items:
            return
        items = items[-self.max_items:]
        self.last_seq, self.last_at = items[-1]["seq"], time.time()
        lines = []
        for f in items:
            tag = " [REPLAY]" if f.get("replay") else " [ARCHIVE]" if f.get("archive") else ""
            lines.append(f"- ({f['source']}{tag}) {f['text']}")
        prompt = "Events, oldest first:\n" + "\n".join(lines)
        out = get_json(self.url + "/v1/chat/completions", timeout=120, body={
            "model": self.model, "max_tokens": 80, "temperature": 0.7,
            "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt + " /no_think"}],
            "chat_template_kwargs": {"enable_thinking": False}})
        text = clean(out["choices"][0]["message"].get("content") or "")
        allowed = numbers(prompt)
        bad = (numbers(text) - allowed) | (claim_words(text) - claim_words(prompt))
        if not text or len(text.split()) > 34 or bad or \
                (re.search(r"\b(live|right now|currently)\b", text, re.I) and all(f.get("replay") or f.get("archive")
                                                                                   for f in items)):
            self.dropped += 1
            return
        self.written += 1
        self.hub.try_publish(E.make("commentary", "line", text,
                                    f"commentary:{self.model}#{items[0]['seq']}-{items[-1]['seq']}", "info",
                                    {"about": [f["seq"] for f in items], "model": self.model,
                                     "written": self.written, "dropped": self.dropped}))
