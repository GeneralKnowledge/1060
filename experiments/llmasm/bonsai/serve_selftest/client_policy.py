# serve.py --agents 2 --agent-policy checks (scheduling contract): request fields accepted, background answered,
# a background request avoids an agent holding a warm conversation, cancel of a waiting and of a running request.
import json, sys, threading, time, urllib.request, urllib.error
U = "http://127.0.0.1:%s" % sys.argv[1]
def post(path, body, timeout=120):
    try:
        r = urllib.request.urlopen(urllib.request.Request(U + path, data=json.dumps(body).encode(),
                                                          headers={"Content-Type": "application/json"}), timeout=timeout)
        return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info if not cond else "")
NT = {"enable_thinking": False}
def chat(content, **kw):
    return dict({"messages": [{"role": "user", "content": content}], "temperature": 0, "chat_template_kwargs": NT}, **kw)
# 1. fields accepted; interactive + background both answered
c, r = post("/v1/chat/completions", chat("hi 1", priority="interactive", rank=1, deadline_ms=5000, conversation="c1", request_id="r1"))
check("interactive request with contract fields", c == 200 and r["choices"][0]["message"]["content"] == "Hello, world! This is the test.", r)
c, r = post("/v1/chat/completions", chat("hi 2", priority="background", pausable=True, request_id="r2"))
check("background request answered", c == 200 and r["choices"][0]["message"]["content"] == "Hello, world! This is the test.", r)
c, r = post("/v1/chat/completions", chat("hi", priority="urgent"))
check("bad priority rejected", c == 400, r)
# 2. a warm conversation (long history, just used) is not displaced by background work
hist = [{"role": "system", "content": "You are a careful agent with a long memory. " * 40}, {"role": "user", "content": "remember this"}]
c, r = post("/v1/chat/completions", {"messages": hist, "temperature": 0, "chat_template_kwargs": NT, "conversation": "warm"})
warm = r["timings"]["agent"]
seen = set()
for i in range(4):
    c, r = post("/v1/chat/completions", chat(f"background job {i}", priority="background"))
    seen.add(r["timings"]["agent"])
check("background jobs avoid the agent holding the warm conversation", warm not in seen, (warm, seen))
big = "background research notes, " * 60
c, r = post("/v1/chat/completions", chat(big + "job A", priority="background"), timeout=20)
c2, r2 = post("/v1/chat/completions", chat(big + "job B", priority="background"), timeout=20)
check("one-shot background states do not block later background jobs (keep=false by default)", c == 200 and c2 == 200, (c, c2))
hist2 = hist + [{"role": "assistant", "content": "Hello, world! This is the test."}, {"role": "user", "content": "next"}]
c, r = post("/v1/chat/completions", {"messages": hist2, "temperature": 0, "chat_template_kwargs": NT, "conversation": "warm"})
check("the warm conversation continues on its agent", r["timings"]["agent"] == warm and r["timings"]["cache_n"] > 0, r["timings"])
# 3. cancel: two long-running requests fill both agents, a third waits; cancel the waiting one, then a running one
res = {}
def run(k, body):
    res[k] = post("/v1/chat/completions", body)
th = [threading.Thread(target=run, args=(k, chat(f"long test {k}", request_id=k, max_tokens=400))) for k in ("L1", "L2")]
[t.start() for t in th]; time.sleep(0.5)
t3 = threading.Thread(target=run, args=("W", chat("hi waiting", request_id="W"))); t3.start(); time.sleep(0.3)
c, r = post("/v1/cancel", {"request_id": "W"})
check("cancel a waiting request", c == 200 and r["state"] == "waiting", r)
t3.join(10)
check("cancelled waiting request answered 409", res.get("W", (0,))[0] == 409, res.get("W"))
c, r = post("/v1/cancel", {"request_id": "L1"})
check("cancel a running request", c == 200 and r["state"] == "running", r)
[t.join(60) for t in th]
check("cancelled running request ends with finish_reason cancelled", res["L1"][0] == 200 and res["L1"][1]["choices"][0]["finish_reason"] == "cancelled", res.get("L1"))
check("the other request is untouched", res["L2"][0] == 200 and res["L2"][1]["choices"][0]["finish_reason"] in ("stop", "length"), res.get("L2"))
c, r = post("/v1/cancel", {"request_id": "nope"})
check("cancel of an unknown id -> 404", c == 404, r)
print("ALL OK" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
