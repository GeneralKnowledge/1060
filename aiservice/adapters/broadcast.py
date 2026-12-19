"""Broadcast's commentary request on the shared client (experiments/broadcast/sources/commentary.py, w9tu9t).

Kept: one short plain-text line (max_tokens 80, temperature 0.7, thinking off, " /no_think" appended as today);
the broadcast's own checks (invented numbers, outcome words, length) stay in commentary.py, unchanged.
New: the call leaves a CallRecord (tag app=broadcast), and failures arrive as AIServiceError with a kind, so the
commentary source can tell "server down" from "bad line".
"""
from __future__ import annotations

from ..client import ModelClient


def commentary_line(client: ModelClient, system: str, prompt: str, max_tokens=80, temperature=0.7) -> str:
    r = client.chat([{"role": "system", "content": system}, {"role": "user", "content": prompt + " /no_think"}],
                    max_tokens=max_tokens, temperature=temperature, think=False,
                    tags={"app": "broadcast", "source": "commentary"})
    return r.text
