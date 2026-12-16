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
c, r = post("/v1/chat/completions", chat("hi 1", priority="interactive", rank=1, deadline_ms=5000, conversation="c1", request_id="req_r001"))
check("interactive request with contract fields", c == 200 and r["choices"][0]["message"]["content"] == "Hello, world! This is the test." and r.get("request_id") == "req_r001", r)
c, r = post("/v1/chat/completions", chat("hi 2", priority="background", pausable=True, request_id="req_r002"))
check("background request answered", c == 200 and r["choices"][0]["message"]["content"] == "Hello, world! This is the test.", r)
c, r = post("/v1/chat/completions", chat("hi", priority="urgent"))
check("bad priority rejected", c == 400, r)
for bad in ({"request_id": "req-1a2b3c"}, {"class": "direct_interaction"}, {"rank": 0.5}, {"cancel": "eas:42"}):
    c, r = post("/v1/chat/completions", chat("hi", **bad))
    check(f"activity/1.0 field rule: {bad} rejected", c == 400, r)
c, r = post("/v1/chat/completions", chat("hi", **{"class": "research", "rank": 4, "deadline_ms": None, "activity_id": "act_0042", "request_id": "req_eas_42"}))
check("activity/1.0 full metadata accepted", c == 200, r)
c, r = post("/v1/cancel", {"request_id": "req_eas_42"})
check("cancel of a finished request -> too_late with its final reason", r.get("result") == "too_late" and r.get("state_before") == "finished" and r.get("final_reason"), r)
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
th = [threading.Thread(target=run, args=(k, chat(f"long test {k}", request_id=k, max_tokens=400))) for k in ("req_L001", "req_L002")]
[t.start() for t in th]; time.sleep(0.5)
t3 = threading.Thread(target=run, args=("req_W001", chat("hi waiting", request_id="req_W001"))); t3.start(); time.sleep(0.3)
c, r = post("/v1/cancel", {"request_id": "req_W001"})
check("cancel a waiting request -> completed", c == 200 and r == {"request_id": "req_W001", "result": "completed", "state_before": "waiting"}, r)
t3.join(10)
check("cancelled waiting request answered 409", res.get("req_W001", (0,))[0] == 409, res.get("req_W001"))
c, r = post("/v1/cancel", {"request_id": "req_L001"})
check("cancel a running request -> accepted", c == 200 and r == {"request_id": "req_L001", "result": "accepted", "state_before": "running"}, r)
[t.join(60) for t in th]
check("cancelled running request ends with finish_reason cancelled", res["req_L001"][0] == 200 and res["req_L001"][1]["choices"][0]["finish_reason"] == "cancelled", res.get("req_L001"))
check("the other request is untouched", res["req_L002"][0] == 200 and res["req_L002"][1]["choices"][0]["finish_reason"] in ("stop", "length"), res.get("req_L002"))
c, r = post("/v1/cancel", {"request_id": "req_nope"})
check("cancel of an unknown id -> unknown", c == 200 and r == {"request_id": "req_nope", "result": "unknown", "state_before": None}, r)
print("ALL OK" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
