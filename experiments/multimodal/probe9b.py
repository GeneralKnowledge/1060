#!/usr/bin/env python3
"""Greedy 9B probe for the isolation check: the same 200-token request 3 times; prints JSON with the reply
hash, median tok/s (wall clock, usage.completion_tokens) and the server's own timings.
    python3 probe9b.py http://127.0.0.1:8099
"""
import hashlib
import json
import statistics
import sys
import time
import urllib.request

body = {"messages": [{"role": "user", "content": "Write a short story about a lighthouse keeper who finds a bicycle."}],
        "max_tokens": 200, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
rates, hashes, text, server = [], set(), "", None
for _ in range(3):
    req = urllib.request.Request(sys.argv[1].rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    d = json.load(urllib.request.urlopen(req, timeout=300))
    dt = time.time() - t0
    text = d["choices"][0]["message"]["content"]
    hashes.add(hashlib.sha256(text.encode()).hexdigest()[:12])
    rates.append(d["usage"]["completion_tokens"] / dt)
    server = d.get("timings")
print(json.dumps({"hash": sorted(hashes), "tok_s_median": round(statistics.median(rates), 1),
                  "tok_s_all": [round(r, 1) for r in rates], "server_timings": server, "head": text[:80]}))
