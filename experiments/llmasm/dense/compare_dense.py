#!/usr/bin/env python3
"""Greedy-id check of dense_pascal against llama-server on the same GGUF.

  compare_dense.py refs  URL OUT.json          # tokenize the prompts, get llama.cpp's greedy ids + top-2 logprobs
  compare_dense.py check REFS.json OURS_DIR URL # compare with our engine's ids (OURS_DIR/p<i>.log), detokenize both

A split is "near-tie" when llama.cpp's own top-2 logprob gap at that position is < 0.1 (the project's rule for
fp32-vs-int8 rounding), otherwise "genuine". Prompts: two plain texts and one chat turn (thinking off).
"""
import json, re, sys, urllib.request

PROMPTS = [
    {"text": "Once upon a time, in a small village by the sea,"},
    {"text": "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n"},
    {"chat": "Explain in three sentences why the sky is blue."},
]
N_GEN = 64
EOG = {1, 130073}   # MiniCPM5 eos_token_id list (config.json); llama-server masks these under ignore_eos


def post(url, path, body):
    r = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=600) as f:
        return json.load(f)


def refs(url, out):
    res = []
    for p in PROMPTS:
        if "chat" in p:
            t = post(url, "/apply-template", {"messages": [{"role": "user", "content": p["chat"]}],
                                              "chat_template_kwargs": {"enable_thinking": False}})["prompt"]
        else:
            t = p["text"]
        ids = post(url, "/tokenize", {"content": t, "add_special": True})["tokens"]
        r = post(url, "/completion", {"prompt": ids, "n_predict": N_GEN, "temperature": 0, "top_k": 1, "n_probs": 2,
                                      "return_tokens": True, "cache_prompt": False, "ignore_eos": True})
        probs = r.get("completion_probabilities") or []
        gen = r.get("tokens") or [c.get("id") for c in probs]
        gaps = []
        for c in probs:
            tl = c.get("top_logprobs") or c.get("probs") or []
            lp = [x.get("logprob", x.get("prob")) for x in tl]
            gaps.append(lp[0] - lp[1] if len(lp) > 1 and None not in lp[:2] else None)
        res.append({"prompt": t, "ids": ids, "llama": gen, "gaps": gaps, "text": r.get("content", "")})
        print(f"prompt {len(res) - 1}: {len(ids)} tokens, llama.cpp generated {len(gen)}")
    json.dump(res, open(out, "w"), indent=1)


def check(refs_f, ours_dir, url):
    res = json.load(open(refs_f))
    exact = near = genuine = 0
    for i, r in enumerate(res):
        log = open(f"{ours_dir}/p{i}.log").read()
        m = re.search(r"generated: ([0-9,]+)", log)
        ours = [int(x) for x in m.group(1).split(",")] if m else []
        ll = r["llama"][:len(ours)]
        k = next((j for j, (a, b) in enumerate(zip(ours, ll)) if a != b), None)
        if k is not None and ours[k] in EOG:   # llama-server ran with ignore_eos (end tokens masked); we picked the end
            exact += 1; verdict = f"identical up to the end of the reply (our token {k} = end token {ours[k]})"
        elif k is None and len(ours) >= len(ll):
            exact += 1; verdict = f"identical over {len(ll)} tokens"
        else:
            g = r["gaps"][k] if k is not None and k < len(r["gaps"]) else None
            kind = "near-tie" if g is not None and g < 0.1 else "genuine"
            near += kind == "near-tie"; genuine += kind == "genuine"
            verdict = f"first split at token {k} (llama.cpp top-2 gap {g if g is None else round(g, 3)}) -> {kind}"
        print(f"prompt {i}: {verdict}")
        try:
            ot = post(url, "/detokenize", {"tokens": ours})["content"]
            print("   ours : " + ot[:300].replace("\n", "\\n"))
            print("   llama: " + r["text"][:300].replace("\n", "\\n"))
        except Exception as e:  # noqa: BLE001
            print(f"   (detokenize failed: {e})")
    print(f"IDS: {exact} identical, {near} near-tie, {genuine} genuine of {len(res)} prompts")


if __name__ == "__main__":
    if sys.argv[1] == "refs":
        refs(sys.argv[2], sys.argv[3])
    else:
        check(sys.argv[2], sys.argv[3], sys.argv[4])
