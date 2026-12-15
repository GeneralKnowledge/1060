#!/usr/bin/env python3
"""Check that Qwen4 and Qwen3.5 share one token space (needed for logit KD).

Downloads tokenizer.json from Qwen/Qwen3.5-4B and the Jinja-compat tokenizer of
Qwen/Qwen4-35B-A3B (tokenizer-compat/tokenizer.json) and compares the BPE
vocab, the merges and the added (special) tokens id by id.
Result 2026-12-15: vocab (248,044) and merges identical; Qwen4 adds 7 audio /
TTS specials at ids 248070-248076 that Qwen3.5 leaves unused; both models pad
the embedding to 248,320 rows.  python3 tok_check.py [cache_dir]
"""
import json
import os
import sys
import urllib.request

FILES = {
    "qwen35": "https://huggingface.co/Qwen/Qwen3.5-4B/resolve/main/tokenizer.json",
    "qwen4": "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/"
             "tokenizer-compat/tokenizer.json",
}


def fetch(cache, key):
    path = os.path.join(cache, key + ".tokenizer.json")
    if not os.path.exists(path):
        urllib.request.urlretrieve(FILES[key], path)
    with open(path) as f:
        return json.load(f)


def main():
    cache = sys.argv[1] if len(sys.argv) > 1 else "/tmp/distil-q4-tok"
    os.makedirs(cache, exist_ok=True)
    a, b = fetch(cache, "qwen4"), fetch(cache, "qwen35")
    va, vb = a["model"]["vocab"], b["model"]["vocab"]
    print(f"BPE vocab: qwen4 {len(va)}, qwen3.5 {len(vb)}, identical={va == vb}")
    print(f"merges identical={a['model'].get('merges') == b['model'].get('merges')}")
    sa = {t["id"]: t["content"] for t in a["added_tokens"]}
    sb = {t["id"]: t["content"] for t in b["added_tokens"]}
    diff = [(i, sa.get(i), sb.get(i)) for i in sorted(set(sa) | set(sb))
            if sa.get(i) != sb.get(i)]
    print(f"special tokens: qwen4 {len(sa)}, qwen3.5 {len(sb)}, differing ids {len(diff)}")
    for i, x, y in diff:
        print(f"  {i}: qwen4={x!r} qwen3.5={y!r}")
    clash = [d for d in diff if d[1] is not None and d[2] is not None]
    print("COMPATIBLE for logit KD" if va == vb and not clash else "NOT COMPATIBLE")


if __name__ == "__main__":
    main()
