#!/usr/bin/env python3
"""Requests for the image-input checks (run_vision.sh), against serve.py --mmproj or llama-server --mmproj
(the same OpenAI API). Writes one JSON line per request: name, content, usage, timings, wall seconds.

    vision_client.py PORT OUT.jsonl text|image [IMAGE_DIR]

text: text-only chats (greedy), for "image input on" = "off" on our server. image: questions about the images in
IMAGE_DIR (make_images.py output + test-1.jpeg): one image, two images, a follow-up turn after an image.
"""
import base64
import json
import os
import sys
import time
import urllib.request

PORT, OUT, SET = sys.argv[1], sys.argv[2], sys.argv[3]
IMD = sys.argv[4] if len(sys.argv) > 4 else ""
U = f"http://127.0.0.1:{PORT}/v1/chat/completions"
NOTHINK = {"enable_thinking": False}


def img(name):
    p = os.path.join(IMD, name)
    mime = "image/jpeg" if name.endswith(".jpg") or name.endswith(".jpeg") else "image/bmp"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(open(p, "rb").read()).decode()}}


def ask(name, messages, max_tokens=96, think=False):
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "seed": 1}
    if not think:
        body["chat_template_kwargs"] = NOTHINK
    t = time.time()
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800))
        rec = {"name": name, "content": r["choices"][0]["message"].get("content"), "reasoning": r["choices"][0]["message"].get("reasoning_content"),
               "usage": r.get("usage"), "timings": r.get("timings"), "wall_s": round(time.time() - t, 2)}
    except Exception as e:   # noqa: BLE001
        rec = {"name": name, "error": str(e)[:300], "wall_s": round(time.time() - t, 2)}
    print(json.dumps(rec)[:400], flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def user(*parts):
    return {"role": "user", "content": list(parts) if len(parts) > 1 or not isinstance(parts[0], str) else parts[0]}


def txt(s):
    return {"type": "text", "text": s}


if SET == "text":
    ask("t-math", [user("What is 17 * 23? Show the working briefly.")])
    ask("t-code", [user("Write a Python function that returns the n-th Fibonacci number iteratively.")], max_tokens=128)
    ask("t-explain", [user("Explain in three sentences why the sky is blue.")])
    ask("t-system", [{"role": "system", "content": "You are a terse assistant."}, user("Name three prime numbers above 50.")])
    ask("t-think", [user("Is 221 a prime number?")], max_tokens=160, think=True)
    ask("t-multiturn", [user("My name is Ada."), {"role": "assistant", "content": "Nice to meet you, Ada."}, user("What is my name?")])
elif SET == "image":
    ask("i-photo", [user(img("test-1.jpeg"), txt("Describe this image in two sentences."))])
    ask("i-square", [user(img("red_square.bmp"), txt("What colour is the square, and what colour is the background? Answer in one sentence."))])
    ask("i-count", [user(img("circles.bmp"), txt("How many green circles are in this image? Answer with a number only."))], max_tokens=16)
    ask("i-stripes", [user(img("stripes.bmp"), txt("Are the stripes in this image horizontal or vertical? Answer in one word."))], max_tokens=16)
    ask("i-two", [user(txt("First image:"), img("red_square.bmp"), txt("Second image:"), img("circles.bmp"),
                       txt("Which image shows circles, the first or the second? Answer in one word."))], max_tokens=16)
    conv = [user(img("test-1.jpeg"), txt("What is the headline in this image?")), ]
    r = ask("i-turn1", conv, max_tokens=48)
    if r.get("content") is not None:
        conv += [{"role": "assistant", "content": r["content"]}, user("What year is the date on it?")]
        ask("i-turn2", conv, max_tokens=32)
    ask("i-after-text", [user("Explain in three sentences why the sky is blue.")])   # text right after images: = t-explain
else:
    sys.exit("set: text or image")
