#!/usr/bin/env python3
"""Collect the same requests from llama-server and from serve.py, then compare.

    python3 serve_compare.py collect --url http://127.0.0.1:8099 --model 9B-Q2_0.gguf --out ours.json [--ours]
    python3 serve_compare.py compare llama.json ours.json

Requests: tokenization of tricky texts, chat-template rendering, three greedy chats, long-context needle
retrieval (~4K, ~8K, ~15K tokens); with --ours also streaming, JSON schema, seeded sampling and multi-turn reuse.
"""
import argparse
import http.client
import socket
import urllib.parse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

TEXTS = [
    "The capital of France is Paris.",
    "def fib(n):\n    return n if n < 2 else fib(n - 1) + fib(n - 2)\n\n\nprint(fib(10))  # 55\n",
    "Le cœur a ses raisons que la raison ne connaît point. Ça va? L'été dernier, j'ai vu 3 éléphants.",
    "我们今天去公园散步，天气非常好。東京は日本の首都です。한국어도 조금 섞어 볼까요?",
    "Emoji 😀👍🏽 and symbols ∑∫√ ≠ ≤ → ←; tabs\tand  double  spaces   triple\n\n\nnewlines\r\nCRLF",
    "<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHi!",
    "don't won't they're we've I'm you'll he'd DON'T It'S 1234567890 3.14159 -42 1e10 0x1F",
    "   leading spaces and trailing spaces   ",
    "Ünïcödé combining: é ä ñ; Arabic مرحبا بالعالم; Hindi नमस्ते दुनिया; Thai สวัสดีชาวโลก",
    '{"thought": "write the module", "action": "write", "path": "roman.py", "content": "def to_roman(n):\\n    ..."}',
]

CONVS = [
    [{"role": "user", "content": "Hello!"}],
    [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Name three colours."}],
    [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "4", "reasoning_content": "Two plus two is four."},
     {"role": "user", "content": "And 3+3?"}],
    [{"role": "system", "content": "You are a coding agent."}, {"role": "user", "content": "Write roman.py"},
     {"role": "assistant", "content": '{"thought": "start", "action": "write", "path": "roman.py", "content": "x = 1\\n"}'},
     {"role": "user", "content": "Result: wrote roman.py (6 bytes)"}],
]

CHATS = [
    "Explain in three sentences why the sky is blue.",
    "Write a Python function that checks whether a string is a palindrome, with a docstring.",
    "List five European capitals and one fact about each.",
]

SCHEMA = {"type": "object", "properties": {"thought": {"type": "string", "maxLength": 400},
                                           "action": {"enum": ["write", "read", "run", "test", "done"]},
                                           "path": {"type": "string", "maxLength": 160}, "content": {"type": "string"}},
          "required": ["thought", "action", "path", "content"]}

MULTI_SYS = ("You are a careful senior Python engineer helping a colleague plan small command-line tools and libraries. "
             "Answer in short numbered steps, mention tests, prefer the standard library, and keep every answer under 120 words. "
             "Rules: 1. Never invent APIs. 2. Name files explicitly. 3. Say which edge cases matter. 4. Prefer clarity over cleverness. "
             "5. When unsure, say what you would check first. 6. Use unittest for tests. 7. Keep functions small and pure where possible. "
             "8. Validate inputs at the boundary and raise ValueError with a clear message. 9. Document behaviour in docstrings. "
             "10. Do not add dependencies.")

NEEDLE = "The secret passcode for the vault is 7341-PELICAN."


def filler(n):
    adj = ["grey", "quiet", "busy", "old", "bright", "narrow", "windy", "distant"]
    noun = ["harbour", "market", "library", "station", "garden", "bridge", "tower", "square"]
    verb = ["crowded", "empty", "closed", "repainted", "flooded", "rebuilt", "lit", "visited"]
    return [f"Note {i}: the {adj[i % 8]} {noun[(i // 8) % 8]} was {verb[(i // 64) % 8]} at {i % 24}:00 on day {i // 24 + 1}."
            for i in range(n)]


def needle_prompt(tok, target):
    """Notes with a passcode a third of the way in, at most `target` tokens (the chat template adds ~20)."""
    def build(n):
        lines = filler(n)
        lines.insert(n // 3, NEEDLE)
        return ("Read the notes below. One of them contains a passcode.\n\n" + "\n".join(lines) +
                "\n\nWhat is the secret passcode for the vault? Answer with the passcode only.")
    per = len(tok.encode("\n".join(filler(400)), special=False)) / 400
    n = int(target / per)
    while n > 10 and len(tok.encode(build(n), special=False)) > target:
        n = int(n * 0.98)
    return build(n)


def post(url, path, body, timeout=1800, raw=False):
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read() if raw else json.loads(r.read())


def chat(url, messages, **kw):
    body = {"messages": messages, "temperature": 0, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(kw)
    t0 = time.time()
    r = post(url, "/v1/chat/completions", body)
    r["_wall_s"] = time.time() - t0
    return r


def collect(a):
    import serve
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    url = a.url
    out = {"tokenize": [], "templates": [], "chats": [], "needles": []}
    for t in ([] if a.only_needles else TEXTS):
        out["tokenize"].append(post(url, "/tokenize", {"content": t, "add_special": False, "parse_special": True})["tokens"])
    for c in ([] if a.only_needles else CONVS):
        for th in (False, True):
            try:
                out["templates"].append(post(url, "/apply-template", {"messages": c, "chat_template_kwargs": {"enable_thinking": th}})["prompt"])
            except Exception as e:   # noqa: BLE001
                out["templates"].append(f"ERROR {e}")
    for q in ([] if a.only_needles else CHATS):
        r = chat(url, [{"role": "user", "content": q}], max_tokens=128)
        out["chats"].append({"content": r["choices"][0]["message"]["content"], "timings": r.get("timings", {}), "wall_s": r["_wall_s"]})
        print("chat:", r["choices"][0]["message"]["content"][:80].replace("\n", " "), "|", json.dumps(r.get("timings", {}))[:200], flush=True)
    for n in a.needles:
        p = needle_prompt(tok, n)
        try:
            r = chat(url, [{"role": "user", "content": p}], max_tokens=32)
            c = r["choices"][0]["message"]["content"]
            out["needles"].append({"target": n, "content": c, "found": "7341" in c and "PELICAN" in c.upper(),
                                   "timings": r.get("timings", {}), "usage": r.get("usage", {}), "wall_s": r["_wall_s"]})
        except Exception as e:   # noqa: BLE001
            out["needles"].append({"target": n, "content": f"ERROR {e}", "found": False})
        print("needle", n, out["needles"][-1]["content"][:60], out["needles"][-1].get("wall_s"), flush=True)
    if a.only_needles:   # long-context run: PASS/FAIL per needle, then the file
        for x in out["needles"]:
            t = x.get("timings", {})
            print(("PASS" if x["found"] else "FAIL") + f" needle ~{x['target']} at ctx {a.ctx_label}: {'found' if x['found'] else repr(x['content'][:60])}"
                  f"  prompt {t.get('prompt_n', '?')} tok in {t.get('prompt_ms', 0) / 1e3:.1f} s, gen {t.get('predicted_per_second', 0):.1f} tok/s", flush=True)
        json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)
        if not all(x["found"] for x in out["needles"]):
            sys.exit(1)
        return
    if a.ours:
        ex = out["extra"] = {}
        raw = post(url, "/v1/chat/completions", {"messages": [{"role": "user", "content": CHATS[0]}], "temperature": 0, "max_tokens": 128,
                                                 "stream": True, "chat_template_kwargs": {"enable_thinking": False}}, raw=True).decode()
        parts = [json.loads(ln[6:]) for ln in raw.split("\n") if ln.startswith("data: {")]
        ex["stream_text"] = "".join(p["choices"][0]["delta"].get("content", "") for p in parts)
        ex["stream_done"] = raw.strip().endswith("[DONE]")
        msgs = [{"role": "system", "content": "You are a coding agent. Reply with one JSON action."},
                {"role": "user", "content": "Write roman.py with to_roman(n) for 1..3999, then tests."}]
        js = []
        for i in range(3):
            r = chat(url, msgs, max_tokens=1500, response_format={"type": "json_schema", "json_schema": {"name": "action", "schema": SCHEMA}})
            c = r["choices"][0]["message"]["content"]
            try:
                o = json.loads(c)
                valid = set(o) == set(SCHEMA["properties"]) and o["action"] in SCHEMA["properties"]["action"]["enum"] and len(o["thought"]) <= 400
            except Exception:   # noqa: BLE001
                valid = False
            js.append({"content": c, "valid": valid, "finish": r["choices"][0]["finish_reason"], "timings": r.get("timings", {})})
            print("json:", valid, c[:100].replace("\n", " "), json.dumps(r.get("timings", {}))[:160], flush=True)
            msgs = msgs + [{"role": "assistant", "content": c}, {"role": "user", "content": "Result: ok. Next action."}]
        ex["json"] = js
        # several conversations with one shared system prompt, interleaved; each reply also requested with
        # cache_prompt false (whole prompt processed) must be identical
        sys_msg = {"role": "system", "content": MULTI_SYS}
        convs = {"A": [sys_msg, {"role": "user", "content": "Describe how you would write roman.py (to_roman, from_roman) in four steps."}],
                 "B": [sys_msg, {"role": "user", "content": "Describe how you would write an LRU cache class in four steps."}]}
        follow = {"A": "Good. Now list three edge cases to test.", "B": "Good. Which data structures will you use and why?"}
        mt = []
        for name in ["A", "B", "A", "B", "B"]:
            msgs = convs[name]
            r = chat(url, msgs, max_tokens=80)
            cold = chat(url, msgs, max_tokens=80, cache_prompt=False)
            c = r["choices"][0]["message"]["content"]
            mt.append({"conv": name, "turn": sum(1 for m in msgs if m["role"] == "user"), "cache_n": r["timings"].get("cache_n", 0),
                       "prompt_tokens": r["usage"]["prompt_tokens"], "prompt_ms": r["timings"].get("prompt_ms", 0),
                       "cold_prompt_ms": cold["timings"].get("prompt_ms", 0), "same_as_cold": c == cold["choices"][0]["message"]["content"]})
            print("multi:", json.dumps(mt[-1]), flush=True)
            convs[name] = msgs + [{"role": "assistant", "content": c}, {"role": "user", "content": follow[name]}]
            follow[name] = "Thanks. Summarise your plan in one sentence."
        ex["multi"] = mt
        ex["multi_sys_tokens"] = len(tok.encode(MULTI_SYS, special=False))
        s1 = chat(url, [{"role": "user", "content": "Write a two-line poem about rain."}], temperature=0.9, seed=42, max_tokens=60)
        s2 = chat(url, [{"role": "user", "content": "Write a two-line poem about rain."}], temperature=0.9, seed=42, max_tokens=60)
        s3 = chat(url, [{"role": "user", "content": "Write a two-line poem about rain."}], temperature=0.9, seed=7, max_tokens=60)
        ex["sampled"] = [x["choices"][0]["message"]["content"] for x in (s1, s2, s3)]
        # streaming clients that disconnect mid-answer (greedy and sampled), each followed at once by a
        # greedy request that must equal chat 0
        dd = []
        for temp in (0, 0.8):
            h = http.client.HTTPConnection(urllib.parse.urlparse(url).hostname, urllib.parse.urlparse(url).port, timeout=600)
            h.request("POST", "/v1/chat/completions", body=json.dumps({"messages": [{"role": "user", "content": CHATS[1]}], "temperature": temp, "seed": 5,
                      "max_tokens": 400, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}), headers={"Content-Type": "application/json"})
            s0 = h.sock
            r = h.getresponse(); n = 0
            while n < 12:
                ln = r.fp.readline()
                if not ln:
                    break
                n += ln.startswith(b"data: {")
            s0.shutdown(socket.SHUT_RDWR); s0.close(); r.close(); h.close()
            t0 = time.time()
            r = chat(url, [{"role": "user", "content": CHATS[0]}], max_tokens=128)
            dd.append({"temperature": temp, "chunks_before_drop": n, "same": r["choices"][0]["message"]["content"] == out["chats"][0]["content"],
                       "wall_s": time.time() - t0})
            print("disconnect:", json.dumps(dd[-1]), flush=True)
        ex["disconnect"] = dd
        ex["sampled_timings"] = s1.get("timings", {})
    json.dump(out, open(a.out, "w"), indent=1, ensure_ascii=False)


def compare(a):
    L, O = json.load(open(a.llama)), json.load(open(a.ours))
    ok = True

    def check(name, cond, info=""):
        nonlocal ok
        ok &= bool(cond)
        print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info else ""))

    bad = [i for i, (x, y) in enumerate(zip(L["tokenize"], O["tokenize"])) if x != y]
    check(f"tokenizer: {len(L['tokenize']) - len(bad)}/{len(L['tokenize'])} texts tokenize identically", not bad,
          "; ".join(f"text {i}: llama {L['tokenize'][i][:12]} ours {O['tokenize'][i][:12]}" for i in bad[:3]))
    badt = [i for i, (x, y) in enumerate(zip(L["templates"], O["templates"])) if x != y]
    check(f"chat template: {len(L['templates']) - len(badt)}/{len(L['templates'])} renderings identical", not badt,
          "; ".join(f"#{i}: llama {L['templates'][i][-60:]!r} ours {O['templates'][i][-60:]!r}" for i in badt[:2]))
    for i, (x, y) in enumerate(zip(L["chats"], O["chats"])):
        a_, b_ = x["content"], y["content"]
        n = next((k for k, (p, q) in enumerate(zip(a_, b_)) if p != q), min(len(a_), len(b_)))
        print(f"INFO greedy chat {i}: identical for {n} of {max(len(a_), len(b_))} chars" +
              ("" if n == len(a_) == len(b_) else f" (llama: ...{a_[max(0, n - 20):n + 30]!r} | ours: ...{b_[max(0, n - 20):n + 30]!r})"))
    for x, y in zip(L["needles"], O["needles"]):
        check(f"needle at ~{y['target']} tokens found by ours", y["found"], repr(y["content"][:80]))
        print(f"INFO needle ~{y['target']}: llama {'found' if x['found'] else 'NOT found'} ({x['content'][:40]!r})")
    ex = O.get("extra", {})
    if ex:
        check("streaming = non-streaming text", ex["stream_text"] == O["chats"][0]["content"] and ex["stream_done"],
              f"{ex['stream_text'][:60]!r} vs {O['chats'][0]['content'][:60]!r}")
        check(f"JSON schema: {sum(j['valid'] for j in ex['json'])}/{len(ex['json'])} replies valid", all(j["valid"] for j in ex["json"]),
              "; ".join(j["content"][:80] for j in ex["json"] if not j["valid"]))
        for d in ex.get("disconnect", []):
            check(f"request right after a client dropped a stream mid-answer (temperature {d['temperature']}) = chat 0", d["same"],
                  f"{d['chunks_before_drop']} chunks read before the drop; next request {d['wall_s']:.1f} s")
        reuse = [j["timings"].get("cache_n", 0) for j in ex["json"]]
        print(f"INFO multi-turn reuse (cached prompt tokens per turn): {reuse}; prompt ms per turn: "
              f"{[round(j['timings'].get('prompt_ms', 0)) for j in ex['json']]}")
        check("multi-turn requests reuse the cache", all(r > 0 for r in reuse[1:]), str(reuse))
        mt = ex.get("multi", [])
        if mt:
            st = ex["multi_sys_tokens"]
            for m in mt:
                print(f"INFO conversation {m['conv']} turn {m['turn']}: {m['prompt_tokens']} prompt tokens, {m['cache_n']} reused; "
                      f"prompt {m['prompt_ms']:.0f} ms vs {m['cold_prompt_ms']:.0f} ms cold; same reply as cold: {m['same_as_cold']}")
            # a difference is classified (exact / near-tie / genuine) by run_serve's replay stage (replay_trace.py)
            print(f"INFO interleaved conversations: {sum(m['same_as_cold'] for m in mt)}/{len(mt)} replies identical to a cold run"
                  + ("" if all(m["same_as_cold"] for m in mt) else " (the rest are classified by the reuse-replay stage)"), flush=True)
            check("interleaved conversations reuse the shared system prompt", all(m["cache_n"] >= 0.9 * st for m in mt[1:]),
                  f"system prompt {st} tokens; reused {[m['cache_n'] for m in mt]}")
            check("a follow-up in the same conversation reuses the previous prompt", mt[-1]["cache_n"] >= 0.9 * mt[-2]["prompt_tokens"],
                  f"{mt[-1]['cache_n']} of previous {mt[-2]['prompt_tokens']}")
        s = ex["sampled"]
        check("seeded sampling is reproducible", s[0] == s[1], f"{s[0][:50]!r} vs {s[1][:50]!r}")
        print(f"INFO sampled (seed 42): {s[0][:90]!r}; seed 7: {s[2][:90]!r}")
    print("\nspeed (tok/s) and time to first token, our server vs llama-server (same Q2_0 model):")
    print(f"{'request':<22}{'prompt tok':>11}{'ours TTFT s':>13}{'llama TTFT s':>13}{'ours gen':>10}{'llama gen':>11}{'ours accept':>12}")
    rows = [(f"chat {i}", x, y) for i, (x, y) in enumerate(zip(L["chats"], O["chats"]))] + \
           [(f"needle ~{y['target']}", x, y) for x, y in zip(L["needles"], O["needles"])]
    for name, x, y in rows:
        tx, ty = x.get("timings", {}), y.get("timings", {})
        acc = f"{ty.get('draft_n_accepted', 0)}/{ty.get('draft_n', 0)}" if ty.get("draft_n") else "-"
        print(f"{name:<22}{ty.get('prompt_n', 0):>11}{ty.get('prompt_ms', 0) / 1e3:>13.2f}{tx.get('prompt_ms', 0) / 1e3:>13.2f}"
              f"{ty.get('predicted_per_second', 0):>10.1f}{tx.get('predicted_per_second', 0):>11.1f}{acc:>12}")
    print("SERVER COMPARE:", "ALL PASS" if ok else "SOME FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--url", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--ours", action="store_true")
    c.add_argument("--needles", type=int, nargs="*", default=[4000, 8000, 15000])
    c.add_argument("--only-needles", action="store_true")
    c.add_argument("--ctx-label", default="")
    k = sub.add_parser("compare")
    k.add_argument("llama")
    k.add_argument("ours")
    a = ap.parse_args()
    if a.cmd == "collect":
        collect(a)
    else:
        sys.exit(0 if compare(a) else 1)


if __name__ == "__main__":
    main()
