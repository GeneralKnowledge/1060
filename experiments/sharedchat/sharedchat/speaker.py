"""4. Speaker: the only part that runs a model, and only when the decision engine chose to contribute.

The prompt is built from the observer's compact state plus a handful of original messages pulled from the archive,
never the whole history. The model may still decline (reply SKIP): that becomes silence.

Backends:
  openai  any OpenAI-style /v1/chat/completions server: our serve.py (Bonsai-9B, the target) or llama-server
          (the cloud stand-in). GPU time = the server's reported prompt_ms + predicted_ms when present, else wall.
  fake    no model: canned text, and a time model of the 9B on the 1060 (for long metric sweeps)
"""
from __future__ import annotations

import json
import time
import urllib.request

from .core import AI_NAME

STYLE = (f"You are '{AI_NAME}', an AI member of a group chat, and you say so if asked. You are not an assistant "
         "answering tickets: you are one voice in a room of people. Write ONE short chat message (at most 2 "
         "sentences, no lists, no greetings, no emojis unless the room uses them). Don't repeat what someone already "
         "said. Write only your own message: no name in front of it, don't speak for anyone else, don't @mention "
         "yourself, and don't copy someone's message. If you have nothing genuinely useful to add, reply with "
         "exactly SKIP.")

TASK = {
    "answer": "Someone asked a question that is still open: {note!r} (asked by {asker}). Answer it briefly and correctly.",
    "summarise": "Someone wants a recap. Summarise what the group has been discussing in 1-2 sentences, naming who said what.",
    "clarify": "The group seems confused about: {note!r}. Ask one short question that would help, or give the missing fact.",
    "contribute": "The group is discussing {note!r}. Add one genuinely new, relevant observation or question, or SKIP.",
}


def build_messages(decision, obs, now, max_raw=14):
    op = decision.opp
    q = next((q for q in obs.questions if op and q.eid == op.target), None)
    raw = obs.recent_raw(max_raw, about=op.topic if op else None, upto=now)
    lines = [f"{m.user}: {m.text}" for m in raw]
    d = obs.digest(now)
    state = f"Room state - topics: {', '.join(d['topics']) or 'none'}; people here: {', '.join(d['people'])}"
    if d["ai_last"] and decision.action == "contribute":
        state += f"; your last message (don't repeat it): {d['ai_last']!r}"
    task = TASK[decision.action].format(note=(op.note if op else ""), asker=(q.user if q else "someone"))
    user = f"{state}\n\nRecent messages:\n" + "\n".join(lines) + f"\n\nYour task: {task}\nYour message:"
    return [{"role": "system", "content": STYLE}, {"role": "user", "content": user}]


class OpenAISpeaker:
    def __init__(self, url="http://127.0.0.1:8099", model="local", max_tokens=80, temperature=0.7, timeout=300):
        self.url = url.rstrip("/") + "/v1/chat/completions"
        self.model, self.max_tokens, self.temperature, self.timeout = model, max_tokens, temperature, timeout

    def generate(self, messages, seed=0, tag=None):
        body = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                "temperature": self.temperature, "seed": seed, "stream": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            out = json.load(r)
        wall = time.perf_counter() - t0
        text = (out["choices"][0]["message"].get("content") or "").strip()
        if "</think>" in text:
            text = text.split("</think>")[-1].strip()
        tm = out.get("timings") or {}
        gpu = (tm.get("prompt_ms", 0) + tm.get("predicted_ms", 0)) / 1000 if tm.get("predicted_ms") else wall
        u = out.get("usage") or {}
        return {"text": text, "gpu_s": gpu, "wall_s": wall, "prompt_tokens": u.get("prompt_tokens", 0),
                "completion_tokens": u.get("completion_tokens", 0)}


class FakeSpeaker:
    """Time model of Bonsai-9B on the 1060 via serve.py (prefill ~280 tok/s, decode ~60 tok/s); canned text."""

    def __init__(self, pp_tok_s=280.0, tg_tok_s=60.0, skip_p=0.05, seed=0):
        import random
        self.pp, self.tg, self.skip_p, self.rng = pp_tok_s, tg_tok_s, skip_p, random.Random(seed)

    def generate(self, messages, seed=0, tag=None):
        prompt_tokens = sum(len(m["content"]) for m in messages) // 4
        user = messages[-1]["content"]
        task = user.split("Your task:")[-1]
        if self.rng.random() < self.skip_p:
            text, n = "SKIP", 2
        elif "you'll look into it" in task:          # only when the resident decided to promise
            text, n = "(fake reply) good question, I'll look into that and get back to you", 14
        else:
            # unique canned text (so the repeat filter tests the decisions, not the canned wording)
            text = f"(fake reply) {task.split('.')[0][:80]} " + " ".join(f"w{self.rng.getrandbits(32):x}" for _ in range(6))
            n = 40
        gpu = prompt_tokens / self.pp + n / self.tg
        return {"text": text, "gpu_s": gpu, "wall_s": gpu, "prompt_tokens": prompt_tokens, "completion_tokens": n}
