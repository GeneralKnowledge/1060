# serve.py image input (--mmproj) against fake_engine.py + fake_embed.py: prompt layout, pool rows, errors
import base64, json, sys, urllib.error, urllib.request
U = "http://127.0.0.1:%s" % sys.argv[1]
ok = True
def check(name, cond, info=""):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name, info if not cond else "")
def post(body, raw=False):
    r = urllib.request.urlopen(urllib.request.Request(U + "/v1/chat/completions", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}), timeout=60)
    return r.read() if raw else json.loads(r.read())
def img(g, v): return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(f"{g} {v}".encode()).decode()}}
def ask(content, **kw):
    b = {"messages": [{"role": "user", "content": content}], "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    b.update(kw); return post(b)
def text(r): return r["choices"][0]["message"]["content"]
r = ask([img("3x2", 1.5), {"type": "text", "text": "what is this?"}])
check("one image", text(r) == "Shown: 3x2 v1.5.", repr(text(r)))
check("prompt tokens count the image rows", r["usage"]["prompt_tokens"] >= 6, r["usage"])
r = ask([{"type": "text", "text": "compare"}, img("3x2", 1.5), img("4x4", 2)])
check("two images in order", text(r) == "Shown: 3x2 v1.5, 4x4 v2.", repr(text(r)))
r = ask([img("4x4", 2), {"type": "text", "text": "and"}, img("4x4", 2)])
check("same image twice", text(r) == "Shown: 4x4 v2, 4x4 v2.", repr(text(r)))
conv = [{"role": "user", "content": [img("2x2", 7), {"type": "text", "text": "look"}]}, {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "and now?"}]
r = post({"messages": conv, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
check("image in an earlier turn", text(r) == "Shown: 2x2 v7.", repr(text(r)))
r = ask("hi")
check("text-only request unchanged", text(r) == "Hello, world! This is the test.", repr(text(r)))
raw = post({"messages": [{"role": "user", "content": [img("3x2", 1.5)]}], "temperature": 0, "stream": True,
            "chat_template_kwargs": {"enable_thinking": False}}, raw=True).decode()
txt = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "") for l in raw.split("\n") if l.startswith("data: {"))
check("stream with an image", txt == "Shown: 3x2 v1.5.", repr(txt))
# pool of 64 rows: 8x8 fills it, the next new image starts the pool over (rows reused -> engine drops caches)
r = ask([img("8x8", 3)]); check("image filling the pool", text(r) == "Shown: 8x8 v3.", repr(text(r)))
r = ask([img("3x3", 4)]); check("pool starts over", text(r) == "Shown: 3x3 v4.", repr(text(r)))
r = ask([img("8x8", 3)]); check("evicted image re-uploaded", text(r) == "Shown: 8x8 v3.", repr(text(r)))
r = ask([img("3x2", 1.5), img("4x4", 2)]); check("after a wrap", text(r) == "Shown: 3x2 v1.5, 4x4 v2.", repr(text(r)))
def status(content):
    try: ask(content); return 200
    except urllib.error.HTTPError as e: return e.code
check("image larger than the pool -> 400", status([img("9x9", 1)]) == 400)
check("remote URL refused -> 400", status([{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]) == 400)
check("undecodable image -> 400", status([{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b"junk").decode()}}]) == 400)
r = ask([img("3x2", 1.5)]); check("server fine after errors", text(r) == "Shown: 3x2 v1.5.", repr(text(r)))
print("ALL OK" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
