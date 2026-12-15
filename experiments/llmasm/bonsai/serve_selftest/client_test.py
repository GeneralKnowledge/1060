import http.client, urllib.error, json, socket, sys, time, urllib.request, random
U = "http://127.0.0.1:%s" % sys.argv[1]
def post(path, body, raw=False):
    r = urllib.request.urlopen(urllib.request.Request(U + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=60)
    return r.read() if raw else json.loads(r.read())
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info if not cond else "")
urllib.request.urlopen(U + "/health").read()
urllib.request.urlopen(U + "/v1/models").read()
random.seed(3)
alpha = "ab cd\n\t é中文😀<|im_end|>{\"x\": 1}  "
for i in range(50):
    s = "".join(random.choice(alpha) for _ in range(30))
    t = post("/tokenize", {"content": s})["tokens"]
    d = post("/detokenize", {"tokens": t})["content"]
    if d != s: check("roundtrip", False, repr((s, d))); break
else: check("tokenize/detokenize roundtrip x50", True)
msgs = [{"role": "user", "content": "hi"}]
r = post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
c = r["choices"][0]
check("greedy content", c["message"]["content"] == "Hello, world! This is the test.", repr(c))
check("finish stop", c["finish_reason"] == "stop", c["finish_reason"])
check("timings", all(k in r["timings"] for k in ("prompt_n", "predicted_n", "predicted_ms", "prompt_ms", "draft_n", "draft_n_accepted")), r.get("timings"))
r = post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "stop": ["world"], "chat_template_kwargs": {"enable_thinking": False}})
check("stop string", r["choices"][0]["message"]["content"] == "Hello, ", repr(r["choices"][0]))
r = post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "max_tokens": 3, "chat_template_kwargs": {"enable_thinking": False}})
check("max_tokens", r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 3, repr(r["choices"][0]) + str(r["usage"]))
raw = post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}, raw=True).decode()
deltas = [json.loads(l[6:]) for l in raw.split("\n") if l.startswith("data: {")]
txt = "".join(d["choices"][0]["delta"].get("content", "") for d in deltas)
check("stream", txt == "Hello, world! This is the test." and raw.strip().endswith("[DONE]") and deltas[-1]["choices"][0]["finish_reason"] == "stop", repr(txt))
raw = post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "stream": True, "stop": ["is the"], "chat_template_kwargs": {"enable_thinking": False}}, raw=True).decode()
txt = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "") for l in raw.split("\n") if l.startswith("data: {"))
check("stream + stop string", txt == "Hello, world! This ", repr(txt))
SCHEMA = {"type": "object", "properties": {"thought": {"type": "string", "maxLength": 400}, "action": {"enum": ["write", "read", "run", "test", "done"]},
          "path": {"type": "string", "maxLength": 160}, "content": {"type": "string"}}, "required": ["thought", "action", "path", "content"]}
jm = [{"role": "user", "content": "answer in json"}]
for temp in (0, 0.7, 1.5):
    r = post("/v1/chat/completions", {"messages": jm, "temperature": temp, "seed": 1, "max_tokens": 300, "chat_template_kwargs": {"enable_thinking": False},
                                      "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": SCHEMA}}})
    c = r["choices"][0]["message"]["content"]
    fr = r["choices"][0]["finish_reason"]
    try: o = json.loads(c); good = set(o) == set(SCHEMA["properties"]) and o["action"] in SCHEMA["properties"]["action"]["enum"] and len(o["thought"]) <= 400
    except Exception as e: good = fr == "length" and temp > 1

    check(f"json schema, temperature {temp}", good, repr(c))
ES = {"type": "object", "properties": {"mode": {"enum": ["auto", None]}, "n": {"enum": [1, 2, 10]}, "ok": {"const": True}},
      "required": ["mode", "n", "ok"]}   # non-string enums: used to crash (string+null) or accept anything
for temp in (0, 0.7):
    r = post("/v1/chat/completions", {"messages": jm, "temperature": temp, "seed": 3, "max_tokens": 200, "chat_template_kwargs": {"enable_thinking": False},
                                      "response_format": {"type": "json_schema", "json_schema": {"name": "e", "schema": ES}}})
    c = r["choices"][0]["message"]["content"]
    try: o = json.loads(c); good = o["mode"] in ("auto", None) and o["n"] in (1, 2, 10) and type(o["n"]) is int and o["ok"] is True
    except Exception: good = False
    check(f"json schema, non-string enum/const, temperature {temp}", good, repr(c))
r = post("/v1/chat/completions", {"messages": msgs, "temperature": 0.8, "seed": 7, "chat_template_kwargs": {"enable_thinking": False}})
check("sampled", len(r["choices"][0]["message"]["content"]) > 0, repr(r["choices"][0]))
r = post("/v1/chat/completions", {"messages": msgs, "temperature": 0})
check("thinking split", "reasoning_content" in r["choices"][0]["message"], repr(r["choices"][0]))
tm = [{"role": "user", "content": "think test"}]
r = post("/v1/chat/completions", {"messages": tm, "temperature": 0})
m = r["choices"][0]["message"]
check("thinking: reasoning_content / content", m.get("reasoning_content") == "Let me think.\nStep two." and m["content"] == "The answer is 4.", repr(m))
raw = post("/v1/chat/completions", {"messages": tm, "temperature": 0, "stream": True}, raw=True).decode()
ds = [json.loads(l[6:])["choices"][0]["delta"] for l in raw.split("\n") if l.startswith("data: {")]
rs = "".join(d.get("reasoning_content", "") for d in ds); cs = "".join(d.get("content", "") for d in ds)
check("thinking: stream keeps reasoning out of content", rs == m.get("reasoning_content") and cs == m["content"], repr((rs, cs)))
p = post("/apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
check("template", p.endswith("<think>\n\n</think>\n\n"), repr(p))
tl = [{"type": "function", "function": {"name": "inspect_system", "description": "d", "parameters": {"type": "object", "properties": {}}}}]
tmsg = [{"role": "user", "content": "gpu?"}, {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function",
        "function": {"name": "inspect_system", "arguments": "{\"component\": \"gpu\"}"}}]}, {"role": "tool", "content": "64"}]
r = post("/v1/chat/completions", {"messages": tmsg, "tools": tl, "temperature": 0, "max_tokens": 5, "chat_template_kwargs": {"enable_thinking": False}})
check("request with tools + tool_calls (string arguments) is served", r["choices"][0]["message"]["content"] is not None, repr(r)[:200])

# a streaming client that disconnects mid-answer, then an immediate new request (the engine must be back in step)
def drop_mid_stream(temp):
    h = http.client.HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=60)
    h.request("POST", "/v1/chat/completions", body=json.dumps({"messages": [{"role": "user", "content": "long test"}], "temperature": temp,
              "seed": 3, "max_tokens": 1000, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}), headers={"Content-Type": "application/json"})
    s0 = h.sock
    r = h.getresponse(); n = 0
    while n < 5:
        if r.fp.readline().startswith(b"data: {"): n += 1
    s0.shutdown(socket.SHUT_RDWR); s0.close(); r.close(); h.close()
for temp in (0, 0.7):
    drop_mid_stream(temp)
    t0 = time.time()
    r = post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
    check(f"request right after a client dropped a stream (temperature {temp})",
          r["choices"][0]["message"]["content"] == "Hello, world! This is the test." and time.time() - t0 < 10, repr(r["choices"][0]))
# request body over the limit (run.sh starts serve.py with --max-body-mb 1): 413 without reading the body
h = http.client.HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=30)
h.putrequest("POST", "/v1/chat/completions"); h.putheader("Content-Type", "application/json"); h.putheader("Content-Length", str(2 << 20)); h.endheaders()
r = h.getresponse(); check("request body over the limit -> 413", r.status == 413, str(r.status)); h.close()
r = post("/v1/chat/completions", {"messages": msgs, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
check("server fine after a 413", r["choices"][0]["message"]["content"] == "Hello, world! This is the test.", repr(r["choices"][0]))
big = [{"role": "user", "content": "ab cd " * 40000}]   # far past --ctx / --agent-ctx
for st in (False, True):
    try:
        urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", data=json.dumps({"messages": big, "stream": st}).encode(),
                                                      headers={"Content-Type": "application/json"}), timeout=60).read(); code = 200
    except urllib.error.HTTPError as e:
        code = e.code
    check(f"prompt over the context -> 400 (stream {st})", code == 400, str(code))
try:   # image input is off unless the server was started with --mmproj
    post("/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}]})
    code = 200
except urllib.error.HTTPError as e:
    code = e.code
check("image without --mmproj -> 400", code == 400, str(code))
print("ALL OK" if ok else "SOME FAILED"); sys.exit(0 if ok else 1)
