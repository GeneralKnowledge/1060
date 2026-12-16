# throughput mode (serve.py --agents N) checks on top of client_test.py: concurrent requests (greedy, JSON schema,
# sampled, thinking) are each answered as if alone; a second turn continues its agent's conversation.
import json, sys, threading, time, urllib.request
U = "http://127.0.0.1:%s" % sys.argv[1]
def post(body):
    r = urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(body).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=120)
    return json.loads(r.read())
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info if not cond else "")
NT = {"enable_thinking": False}
SCHEMA = {"type": "object", "properties": {"thought": {"type": "string"}, "action": {"enum": ["write", "read", "run", "test", "done"]},
          "path": {"type": "string"}, "content": {"type": "string"}}, "required": ["thought", "action", "path", "content"]}
jobs = []
for i in range(12):
    k = i % 4
    if k == 0: jobs.append(({"messages": [{"role": "user", "content": f"hi {i}"}], "temperature": 0, "chat_template_kwargs": NT},
                            lambda m: m["content"] == "Hello, world! This is the test."))
    if k == 1: jobs.append(({"messages": [{"role": "user", "content": f"answer in json {i}"}], "temperature": 0, "chat_template_kwargs": NT,
                             "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}},
                            lambda m: json.loads(m["content"])["action"] == "write"))
    if k == 2: jobs.append(({"messages": [{"role": "user", "content": f"think test {i}"}], "temperature": 0},
                            lambda m: m.get("reasoning_content") == "Let me think.\nStep two." and m["content"] == "The answer is 4."))
    if k == 3: jobs.append(({"messages": [{"role": "user", "content": f"hi {i}"}], "temperature": 0.7, "seed": i, "chat_template_kwargs": NT},
                            lambda m: len(m["content"]) > 0))
res = [None] * len(jobs)
def run(i):
    try: res[i] = post(jobs[i][0])
    except Exception as e: res[i] = e
t0 = time.time()
th = [threading.Thread(target=run, args=(i,)) for i in range(len(jobs))]
[t.start() for t in th]; [t.join() for t in th]
wall = time.time() - t0
bad = [i for i, r in enumerate(res) if isinstance(r, Exception) or not jobs[i][1](r["choices"][0]["message"])]
check(f"{len(jobs)} concurrent requests (greedy, JSON schema, thinking, sampled) each correct", not bad, [res[i] for i in bad][:2])
agents = sorted({r["timings"]["agent"] for r in res if not isinstance(r, Exception)})
check("requests spread over the agents", len(agents) > 1, agents)
print(f"INFO {len(jobs)} requests in {wall:.2f} s on agents {agents}")
# second turn of one conversation: continues its agent's state
m1 = [{"role": "system", "content": "You are a helpful agent. " * 6}, {"role": "user", "content": "hi again, " * 12}]
r1 = post({"messages": m1, "temperature": 0, "chat_template_kwargs": NT})
m2 = m1 + [{"role": "assistant", "content": r1["choices"][0]["message"]["content"]}, {"role": "user", "content": "and then?"}]
r2 = post({"messages": m2, "temperature": 0, "chat_template_kwargs": NT})
t2 = r2["timings"]
check("second turn answered", r2["choices"][0]["message"]["content"] == "Hello, world! This is the test.", r2["choices"][0])
print(f"INFO second turn: agent {t2['agent']} (first {r1['timings']['agent']}), reused {t2['cache_n']} of {r2['usage']['prompt_tokens']} from {t2['cache_from']}")
check("second turn on the same agent", t2["agent"] == r1["timings"]["agent"], (t2, r1["timings"]))
check("second turn continues from the turn-boundary checkpoint", t2["cache_from"] in ("ckpt", "live") and t2["cache_n"] > 0, t2)
print("ALL OK" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
