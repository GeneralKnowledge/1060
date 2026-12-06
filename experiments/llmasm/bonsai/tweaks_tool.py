#!/usr/bin/env python3
"""Helpers for run_tweaks.sh (easy speed toggles of the no-CUDA Bonsai engine, see tweaks.h). Stdlib only.

  tweaks_tool.py prep PORT DATA_DIR OUT_DIR       tokenize the teacher texts (llama-server /tokenize on PORT)
                                                  and report which output-head sizes cover English + code
  tweaks_tool.py rank OUT_DIR LOG...              average block influence from BONSAI_IMPORTANCE logs and
                                                  write skip lists (skip_2.txt, skip_4.txt, ...)
  tweaks_tool.py row OUT_DIR NAME BASE_LOG LOG    one result row: agreement with the base config on the
                                                  teacher positions, accuracy vs the text, tok/s, acceptance
"""
import json
import re
import statistics
import sys
import urllib.request
from pathlib import Path

TEMPLATE = "<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{a}"
CUT = 0.6          # teacher text = prompt + the first 60% of the model's own answer; decode continues from there
HEADS = [16384, 32768, 49152, 65536, 98304, 131072]


def tokenize(port, text):
    body = json.dumps({"content": text, "add_special": False, "parse_special": True}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["tokens"]


def prep(port, data, out):
    data, out = Path(data), Path(out)
    im = tokenize(port, "<|im_start|>")
    if len(im) != 1:
        sys.exit(f"FAIL: /tokenize does not parse special tokens (<|im_start|> -> {im})")
    end = tokenize(port, "<|im_end|>")[0]
    for line in (data / "teacher.jsonl").read_text().splitlines():
        t = json.loads(line)
        a = t["assistant"][: int(len(t["assistant"]) * CUT)]
        ids = tokenize(port, TEMPLATE.format(u=t["user"], a=a))
        (out / f"teacher_{t['name']}.ids").write_text(",".join(map(str, ids)))
        print(f"teacher {t['name']}: {len(ids)} tokens")
    # head coverage: every token of the model's own answers (E9 maths + code), GSM8K questions and code prompts
    texts = [json.loads(l)["text"] for l in (data / "outputs_e9_9b.jsonl").read_text().splitlines() if l.strip()]
    texts += [json.loads(l)["question"] for l in (data / "gsm8k-test-first50.jsonl").read_text().splitlines() if l.strip()]
    texts += [json.loads(l)["prompt"] for l in (data / "code-tasks-v0.jsonl").read_text().splitlines() if l.strip()]
    toks = [tokenize(port, s) for s in texts]
    flat = [i for t in toks for i in t]
    lines = [f"special ids: <|im_start|> {im[0]}, <|im_end|> {end}",
             f"coverage corpus: {len(texts)} texts, {len(flat)} tokens, largest normal id used {max(flat)}"]
    for n in HEADS:
        miss = sum(1 for i in flat if n <= i < im[0])
        texts_hit = sum(1 for t in toks if any(n <= i < im[0] for i in t))
        lines.append(f"head {n:6d}: {miss:5d} tokens ({100 * miss / len(flat):.3f}%) outside, in {texts_hit}/{len(texts)} texts")
    (out / "coverage.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


IMP = re.compile(r"\[importance\] layer +(\d+) (\w+) +bi ([\d.]+) rel ([\d.]+)")


def rank(out, logs):
    out = Path(out)
    bi, kind = {}, {}
    for log in logs:
        for m in IMP.finditer(Path(log).read_text()):
            l = int(m.group(1))
            bi.setdefault(l, []).append(float(m.group(3)))
            kind[l] = m.group(2)
    if not bi:
        sys.exit("FAIL: no [importance] lines")
    L = max(bi) + 1
    avg = {l: statistics.mean(v) for l, v in bi.items()}
    order = sorted((l for l in avg if 0 < l < L - 1), key=lambda l: avg[l])   # never the first or last layer
    lines = ["layer  type   block influence (mean over texts; low = layer changes little)"]
    for l in range(L):
        lines.append(f"{l:5d}  {kind[l]:5s}  {avg[l]:.5f}" + ("" if 0 < l < L - 1 else "  (never skipped)"))
    lines.append("least important first: " + " ".join(str(l) for l in order))
    for k in (2, 4, 6, 8):
        (out / f"skip_{k}.txt").write_text(",".join(str(l) for l in sorted(order[:k])))
        lines.append(f"skip {k}: {','.join(str(l) for l in sorted(order[:k]))}")
    (out / "importance.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def parse(log):
    s = Path(log).read_text()
    m = re.search(r"argmax per position: ([\d,]+)", s)
    am = [int(x) for x in m.group(1).split(",")] if m else []
    tps = [float(x) for x in re.findall(r"MTP decode: .*?= ([\d.]+) tok/s", s)]
    acc = re.search(r"draft acceptance ([\d.]+)%", s)
    mean = re.search(r"mean ([\d.]+); draft", s)
    return am, tps, (float(acc.group(1)) if acc else None), (float(mean.group(1)) if mean else None)


def row(out, name, base_log, log):
    out = Path(out)
    text = name.split(":")[0]
    ids = [int(x) for x in (out / f"teacher_{text}.ids").read_text().split(",")]
    np_ = len(ids)
    b, _, _, _ = parse(base_log)
    a, tps, acc, mean = parse(log)
    if not a or not b:
        r = f"{name:28s} FAILED (no argmax line)"
    else:
        n = np_ - 1                                     # teacher-forced positions
        agree = sum(x == y for x, y in zip(a[:n], b[:n])) / n
        truth = sum(a[i] == ids[i + 1] for i in range(n)) / n
        gen_a, gen_b = a[n:], b[n:]
        same = next((i for i, (x, y) in enumerate(zip(gen_a, gen_b)) if x != y), min(len(gen_a), len(gen_b)))
        t = statistics.median(tps[1:]) if len(tps) > 1 else (tps[0] if tps else 0)
        r = (f"{name:28s} agree {100 * agree:5.1f}%  text-acc {100 * truth:5.1f}%  same-gen {same:3d}/{len(gen_b)}  "
             f"{t:6.1f} tok/s  accept {acc if acc is not None else float('nan'):5.1f}%  mean/pass {mean or 0:.2f}")
    with open(out / "results.txt", "a") as f:
        f.write(r + "\n")
    print(r)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        prep(int(sys.argv[2]), sys.argv[3], sys.argv[4])
    elif cmd == "rank":
        rank(sys.argv[2], sys.argv[3:])
    elif cmd == "row":
        row(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
    else:
        sys.exit(__doc__)
