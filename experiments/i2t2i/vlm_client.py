#!/usr/bin/env python3
"""The Bonsai-9B side of image -> text -> image: talks to serve.py --mmproj (or llama-server --mmproj, same API).

    vlm_client.py PORT describe MANIFEST OUT.jsonl     # caption each photo + one edited caption
    vlm_client.py PORT judge    PAIRS.jsonl OUT.jsonl  # score each (original, generated) pair

describe: for each photo, turn 1 asks for a prompt-style description (what an image generator needs: subject,
setting, layout, colours, light, style), turn 2 asks for one clear change to it (season, time of day, weather,
art style ...) as CHANGE + PROMPT. Greedy, thinking off.

judge: "pick" items show the photo and two caption-only images (its own and another photo's, random order) and
ask which came from the photo: an objective check, chance = 50%. Other items show the original (image A) and a generated image (image B) in one chat and asks for a 0-10 score of how
well B matches A, then, for edited prompts, whether B shows the asked change. Pairs with kind "shuffled" are
originals against a different photo's generated image: their scores show what "unrelated" looks like.
"""
import base64
import json
import re
import sys
import time
import urllib.request

PORT, MODE, IN, OUT = sys.argv[1:5]
U = f"http://127.0.0.1:{PORT}/v1/chat/completions"

DESCRIBE = ("Describe this photo as a prompt for a text-to-image generator, so that it could redraw the photo as "
            "closely as possible. Cover the main subject, the setting, the composition and camera angle, the "
            "colours, the lighting and the photographic style. One paragraph, at most 90 words, no preamble: start "
            "with the subject.")
EDIT = ("Now pick one clear, visible change to this scene, for example a different season, time of day, weather, "
        "or art style. Keep everything else the same. Reply in exactly this form:\n"
        "CHANGE: <the change in a few words>\nPROMPT: <the full new description, at most 90 words>")
JUDGE = ("Image A is a photo. Image B was generated from a text description of it. Rate how closely image B "
         "matches image A in subject, layout, colours and style, from 0 (unrelated) to 10 (the same scene). "
         "Reply with the number first, then one short sentence.")
PICK = ("Image A is a photo. Images 1 and 2 were each generated from a text description of a photo, and only one of "
        "them from image A's description. Which one, 1 or 2? Answer with the number only.")
CHECK = "Image B was meant to show image A with this change: {change}. Does it show that change? Answer yes or no first, then a few words."


def img(path):
    return {"type": "image_url", "image_url": {"url": "data:image/" + ("png" if path.endswith(".png") else "jpeg")
                                               + ";base64," + base64.b64encode(open(path, "rb").read()).decode()}}


def chat(messages, max_tokens):
    body = {"messages": messages, "temperature": 0, "max_tokens": max_tokens, "seed": 1,
            "chat_template_kwargs": {"enable_thinking": False}}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=1800))
    m = r["choices"][0]["message"]
    return (m.get("content") or "").strip(), {"usage": r.get("usage"), "timings": r.get("timings"), "wall_s": round(time.time() - t, 2)}


def emit(rec):
    print(json.dumps(rec)[:300], flush=True)
    with open(OUT, "a") as f:
        f.write(json.dumps(rec) + "\n")


def describe():
    for m in map(json.loads, open(IN)):
        rec = {"id": m["id"]}
        try:
            conv = [{"role": "user", "content": [img(m["file"]), {"type": "text", "text": DESCRIBE}]}]
            rec["caption"], rec["t1"] = chat(conv, 192)
            conv += [{"role": "assistant", "content": rec["caption"]}, {"role": "user", "content": EDIT}]
            out, rec["t2"] = chat(conv, 224)
            ch, pr = re.search(r"CHANGE:\s*(.+)", out), re.search(r"PROMPT:\s*(.+)", out, re.S)
            rec["change"], rec["edit_prompt"] = (ch.group(1).strip() if ch else ""), (pr.group(1).strip() if pr else "")
            if not (ch and pr):
                rec["edit_raw"] = out
        except Exception as e:   # noqa: BLE001
            rec["error"] = str(e)[:300]
        emit(rec)


def judge():
    for p in map(json.loads, open(IN)):
        rec = dict(p)
        try:
            if p["kind"] == "pick":
                one, two = (p["gen"], p["alt"]) if p["right"] == 1 else (p["alt"], p["gen"])
                parts = [{"type": "text", "text": "Image A:"}, img(p["orig"]), {"type": "text", "text": "Image 1:"}, img(one),
                         {"type": "text", "text": "Image 2:"}, img(two), {"type": "text", "text": PICK}]
                out, rec["t"] = chat([{"role": "user", "content": parts}], 8)
                rec["judge"] = out
                n = re.search(r"[12]", out)
                rec["picked"] = int(n.group(0)) if n else None
                emit(rec)
                continue
            ab = [{"type": "text", "text": "Image A:"}, img(p["orig"]), {"type": "text", "text": "Image B:"}, img(p["gen"])]
            out, rec["t"] = chat([{"role": "user", "content": ab + [{"type": "text", "text": JUDGE}]}], 48)
            rec["judge"] = out
            n = re.match(r"\D{0,12}?(\d+(?:\.\d+)?)", out)
            rec["score"] = min(10.0, float(n.group(1))) if n else None
            if p.get("change"):
                out2, _ = chat([{"role": "user", "content": ab + [{"type": "text", "text": CHECK.format(change=p["change"])}]}], 24)
                rec["change_check"] = out2
                rec["change_ok"] = out2.lower().lstrip(" *\"'").startswith("yes")
        except Exception as e:   # noqa: BLE001
            rec["error"] = str(e)[:300]
        emit(rec)


{"describe": describe, "judge": judge}[MODE]()
