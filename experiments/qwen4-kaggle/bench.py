#!/usr/bin/env python3
"""Benchmark one Qwen4-35B-A3B GGUF config on stock llama-server (stdlib only).

Starts llama-server with the given flags, then measures and writes OUT/<tag>.json (+ eval rows in
OUT/<tag>_eval.jsonl, server log tail in OUT/<tag>_server.log):
  load      seconds from launch to /health ok, VRAM per GPU after load and peak, server RSS
  sanity    5 short prompts, full replies (greedy, thinking off)
  prompt    prompt-processing tok/s at ~512 / 4K / 16K tokens (cache off)
  decode    3 prompts x 256 tokens (ignore_eos), tok/s; with --mtp also draft acceptance
  quality   GSM8K first 50 + 10 coding tasks (512 cap), MATH-500 L4-5 first 30 (2048 cap)
            greedy, thinking off: the same sets and grader as the 1060 lab's E-series (eval_tasks.py)

  python3 bench.py --bin DIR --tag NAME --out DIR [--parts load,sanity,prompt,decode,easy,hard] -- SERVER ARGS...
"""
import argparse
import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
PORT = 8199
MATH_SUFFIX = ("\n\nSolve the problem. Think step by step briefly, then give the final answer on the "
               "last line in the form 'Answer: <number>'.")
NO_THINK = {"enable_thinking": False, "reasoning_effort": "off"}


def post(path, body, timeout=1800):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def healthy():
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def vram():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout
        return {int(i): int(u) for i, u, _ in (l.split(",") for l in out.strip().splitlines())}
    except Exception:
        return {}


def rss_mib(pid):
    try:
        for l in open(f"/proc/{pid}/status"):
            if l.startswith("VmRSS:"):
                return int(l.split()[1]) // 1024
    except Exception:
        return None


class Peak(threading.Thread):
    """Polls VRAM per GPU and server RSS every 2 s, keeps the maximum."""
    def __init__(self, pid):
        super().__init__(daemon=True)
        self.pid, self.vram, self.rss, self.stop = pid, {}, 0, False

    def run(self):
        while not self.stop:
            for k, v in vram().items():
                self.vram[k] = max(self.vram.get(k, 0), v)
            self.rss = max(self.rss, rss_mib(self.pid) or 0)
            time.sleep(2)


def chat(prompt, max_tokens, **extra):
    t0 = time.time()
    body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "seed": 1,
            "max_tokens": max_tokens, "chat_template_kwargs": NO_THINK}
    body.update(extra)
    r = post("/v1/chat/completions", body)
    ch = r["choices"][0]
    msg = ch["message"]
    return {"text": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
            "finish": ch.get("finish_reason"), "timings": r.get("timings", {}), "wall": round(time.time() - t0, 2)}


# ---- grading: copied from experiments/lowbit/eval_tasks.py (wjkljw) so scores compare with E1-E11 ----
def num(s):
    try:
        return float(s.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


ANSWER_RE = re.compile(r"Answer:[ \t]*\**[ \t]*\$?[ \t]*(-?[\d,]*\.?\d+)([ \t]*/[ \t]*-?[\d,]*\.?\d+)?(?!\d|[.,]\d|[ \t]*/)")


def math_answer(text):
    i = text.rfind("Answer:")
    m = ANSWER_RE.match(text, i) if i >= 0 else None
    if not m:
        return None
    whole, frac = m.groups()
    v = num(whole)
    if v is not None and frac:
        d = num(frac.strip().lstrip("/").strip())
        v = v / d if d else None
    return v


def _limits():
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))


def run_code(text, tests):
    m = re.findall(r"```(?:python)?\n(.*?)```", text, re.S)
    code = m[0] if m else text
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.py"
        mark = "__TESTS_DONE_" + secrets.token_hex(16) + "__"
        f.write_text(code + "\n\n" + tests + f"\nprint({mark!r})\n")
        out, err = Path(d) / "out.txt", Path(d) / "err.txt"
        try:
            with open(out, "w") as fo, open(err, "w") as fe:
                p = subprocess.run([sys.executable, "-I", str(f)], cwd=d, stdout=fo, stderr=fe,
                                   timeout=10, preexec_fn=_limits)
        except subprocess.TimeoutExpired:
            return False, "timeout"
        tail = out.read_text(errors="replace")[-2000:]
        ok = p.returncode == 0 and tail.rstrip().endswith(mark)
        return ok, err.read_text(errors="replace")[-300:] or ("" if ok else "tests did not complete")


SANITY = [
    "What is the capital of Australia? One word.",
    "Write a Python one-liner that reverses the words in a string s.",
    "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Answer briefly.",
    "Give a JSON object with keys name (string) and primes (the first five primes). Only the JSON.",
    "Explain in two sentences what a mixture-of-experts language model is.",
]

FILLER = ("Report {i}: The northern warehouse received {a} crates of apples and shipped {b} crates to the "
          "city market, while the southern depot logged {c} deliveries of grain and noted that the river "
          "level stood at {d} centimetres. ")


def long_prompt(words):
    parts, i = [], 0
    while sum(len(p.split()) for p in parts) < words:
        parts.append(FILLER.format(i=i, a=17 * i % 911, b=31 * i % 577, c=7 * i % 97, d=100 + 13 * i % 300))
        i += 1
    return "".join(parts) + "\n\nHow many reports are there above? Reply with the number only."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", default="load,sanity,prompt,decode,easy,hard")
    ap.add_argument("--mtp", action="store_true", help="server runs MTP drafting; decode records acceptance")
    ap.add_argument("--load-timeout", type=int, default=1500)
    ap.add_argument("server_args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    sargs = [x for x in a.server_args if x != "--"]
    parts = set(a.parts.split(","))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"tag": a.tag, "server_args": sargs, "mtp": a.mtp, "parts": sorted(parts), "ok": False}
    resf = out / f"{a.tag}.json"

    def save():
        resf.write_text(json.dumps(res, indent=1))

    log_path = out / f"{a.tag}_server.full.log"
    log = open(log_path, "w")
    v0 = vram()
    t0 = time.time()
    proc = subprocess.Popen([str(Path(a.bin) / "llama-server"), "--host", "127.0.0.1", "--port", str(PORT), *sargs],
                            stdout=log, stderr=subprocess.STDOUT)
    peak = Peak(proc.pid)
    peak.start()
    try:
        while not healthy():
            if proc.poll() is not None:
                res["error"] = f"server exited with {proc.returncode} during load"
                return
            if time.time() - t0 > a.load_timeout:
                res["error"] = f"server not ready after {a.load_timeout} s"
                return
            time.sleep(1)
        res["load_s"] = round(time.time() - t0, 1)
        time.sleep(3)
        res["vram_before_mib"] = v0
        res["vram_after_load_mib"] = vram()
        res["rss_after_load_mib"] = rss_mib(proc.pid)
        print(a.tag, "loaded in", res["load_s"], "s; VRAM", res["vram_after_load_mib"], flush=True)
        save()

        if "sanity" in parts:
            res["sanity"] = []
            for p in SANITY:
                r = chat(p, 400)
                res["sanity"].append({"prompt": p, "text": r["text"], "reasoning": r["reasoning"][:400],
                                      "finish": r["finish"], "tps": r["timings"].get("predicted_per_second")})
                print(a.tag, "sanity:", r["text"][:160].replace("\n", " | "), flush=True)
            save()

        if "prompt" in parts:
            res["prompt"] = []
            for words in (380, 3000, 12000):
                try:
                    r = chat(long_prompt(words), 8, cache_prompt=False)
                    tm = r["timings"]
                    row = {"prompt_n": tm.get("prompt_n"), "prompt_tps": tm.get("prompt_per_second"),
                           "prompt_ms": tm.get("prompt_ms"), "answer": r["text"].strip()[:40]}
                except Exception as e:
                    row = {"words": words, "error": repr(e)[:300]}
                res["prompt"].append(row)
                print(a.tag, "prompt:", row, flush=True)
                save()

        if "decode" in parts:
            res["decode"] = []
            for p in ("Write a detailed story about a lighthouse keeper who finds a message in a bottle.",
                      "Explain step by step how a hash map works, with a Python example.",
                      "List and describe twenty interesting facts about the planet Jupiter."):
                r = chat(p, 256, ignore_eos=True)
                tm = r["timings"]
                row = {"n": tm.get("predicted_n"), "tps": tm.get("predicted_per_second"),
                       "draft_n": tm.get("draft_n"), "draft_accepted": tm.get("draft_n_accepted"),
                       "text_head": r["text"][:300], "text": r["text"], "timings": tm}
                res["decode"].append(row)
                print(a.tag, "decode:", row["n"], "tok", row["tps"], "tok/s", "draft", row["draft_n"],
                      row["draft_accepted"], flush=True)
            save()

        for part, data, cap in (("easy", ["gsm8k-test-first50.jsonl", "code-tasks-v0.jsonl"], 512),
                                ("hard", ["math500-l45-int-first30.jsonl"], 2048)):
            if part not in parts:
                continue
            s = {"math_correct": 0, "math_n": 0, "code_pass": 0, "code_n": 0, "cap_hits": 0, "tps": []}
            t1 = time.time()
            with open(out / f"{a.tag}_eval_{part}.jsonl", "w") as fo:
                for fname in data:
                    for item in map(json.loads, (HERE / "data" / fname).read_text().splitlines()):
                        if "tests" in item:
                            r = chat(item["prompt"], cap)
                            ok, err = run_code(r["text"], item["tests"])
                            s["code_pass"] += ok
                            s["code_n"] += 1
                            row = {"id": item["id"], "ok": ok, "err": err}
                        else:
                            r = chat(item["question"] + MATH_SUFFIX, cap)
                            got = math_answer(r["text"])
                            ok = got is not None and abs(got - float(item["answer"])) < 1e-6
                            s["math_correct"] += ok
                            s["math_n"] += 1
                            row = {"id": item["id"], "ok": ok, "got": got, "want": item["answer"]}
                        tm = r["timings"]
                        s["cap_hits"] += r["finish"] == "length"
                        s["tps"].append(tm.get("predicted_per_second") or 0)
                        row.update(finish=r["finish"], tokens=tm.get("predicted_n"), tps=tm.get("predicted_per_second"),
                                   text=r["text"])
                        fo.write(json.dumps(row) + "\n")
                        fo.flush()
                        print(a.tag, part, item["id"], "ok" if ok else "WRONG", flush=True)
            t = sorted(x for x in s.pop("tps") if x)
            s["median_tps"] = round(t[len(t) // 2], 2) if t else None
            s["wall_s"] = round(time.time() - t1, 1)
            res[part] = s
            print(a.tag, part, json.dumps(s), flush=True)
            save()
        res["ok"] = True
    except Exception as e:
        res["error"] = repr(e)[:500]
    finally:
        peak.stop = True
        time.sleep(2.5)
        res["vram_peak_mib"] = peak.vram
        res["rss_peak_mib"] = peak.rss
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.close()
        lines = log_path.read_text(errors="replace").splitlines()
        # keep the load banner (device / offload / buffer lines) and the tail; the full log stays out of the output
        keep = [l for l in lines[:400] if re.search(r"CUDA|offload|buffer|model size|n_ctx|error|warn|ple|engram|mtp|spec|arch|type|split", l, re.I)]
        (out / f"{a.tag}_server.log").write_text("\n".join(keep[:250] + ["...", *lines[-80:]]) + "\n")
        log_path.unlink()
        save()
        print(a.tag, "done ok" if res["ok"] else f"FAILED: {res.get('error')}", flush=True)
    sys.exit(0 if res["ok"] else 1)


if __name__ == "__main__":
    main()
