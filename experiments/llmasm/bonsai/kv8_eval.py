#!/usr/bin/env python3
"""Quality of a quantized K/V cache (bonsai_serve BONSAI_KV=8|4|3, kv8.h) against the fp16 cache, on the 9B.
Thread "Test 8-bit KV cache quality on the 9B" (2026-12-08). Everything except the K/V format is identical between
configs (same model, same prompts, MTP off, greedy), so any difference comes from the cache format.

Subcommands
  calib   fp16 run over kvq_corpus/calib.txt (a different book than the test text), KVDUMP, per-channel absmax ->
          KVQCAL file for the static schemes (tensor / head / chan / tokchan)
  run     one engine process per config; per document and context length N:
            tf      teacher-forced window of W tokens after position N: NLL of the true token (full-vocab log-sum-exp
                    from the engine), argmax, top-64 logits
            greedy  greedy continuation (host-picked argmax of the same top-64) from position N: ids + top-64 per step
            qa      retrieval at several depths, two-hop facts, verbatim recall of passages (attention-heavy)
            speed   GEN G decode tok/s from position N; prompt ms of the cold prefill
            dump    KVDUMP of the first positions (validation of the write path against a numpy simulation)
          -> <out>/<config>.json
  sim     numpy: quantize the fp16 dump with each scheme (same rules as kv8_kernels.cuh), compare to the engine's
          dumps (write-path check) and give per-layer reconstruction error
  report  compare every config with fp16 -> SUMMARY.md, raw tables (nothing collapsed into one score)

Configs: "name:ENV=VAL,ENV=VAL" with short names KV, K, V, CAL, LAYERS, MARGIN (-> BONSAI_KV, BONSAI_KVQ_K, ...);
fp16 is "fp16:".
"""
import argparse, json, lzma, os, re, struct, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import serve  # noqa: E402  (tokenizer)

IM_END = 248046
ENV_SHORT = {"KV": "BONSAI_KV", "VB": "BONSAI_KV_V", "K": "BONSAI_KVQ_K", "V": "BONSAI_KVQ_V", "CAL": "BONSAI_KVQ_CAL", "LAYERS": "BONSAI_KVQ_LAYERS",
             "MARGIN": "BONSAI_KVQ_MARGIN",
             # lossy_eval.py (thread "Find quality-preserving non-exact speedups")
             "SVS": "BONSAI_SV_SCALE", "UPSKIP": "BONSAI_UPSKIP_T", "PFS": "BONSAI_PF_SCALE"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ engine
class Eng:
    def __init__(self, a, env_extra, logf):
        env = dict(os.environ)
        for k in list(env):
            if k.startswith("BONSAI_KV") or k in ("BONSAI_MTP",):
                del env[k]
        env.update(env_extra)
        env.setdefault("BONSAI_NCK", "2")   # PTQ1_0 defaults to 0 checkpoints; the tasks reuse the prefix at N
        self.logf = logf
        self.log = []
        cmd = [a.serve, a.model, a.cubin, str(a.ctx)]
        logf.write(f"\n=== {' '.join(cmd)} env {env_extra}\n")
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, bufsize=0)
        t0 = time.time()
        while True:
            ln = self.rd()
            if ln.startswith("READY"):
                f = ln.split()
                self.V, self.ctx, self.T = int(f[1]), int(f[2]), int(f[3])
                self.load_s = time.time() - t0
                break

    def rd(self):
        while True:
            ln = self.p.stdout.readline()
            if not ln:
                raise RuntimeError(f"engine exited (code {self.p.poll()}); last log: {self.log[-5:]}")
            ln = ln.decode(errors="replace").rstrip("\n")
            if ln.startswith("[") or ln.startswith("nvp") or ln.startswith("FATAL") or not ln:
                self.log.append(ln)
                self.logf.write(ln + "\n"); self.logf.flush()
                if "FATAL" in ln or ln.startswith("[serve] FAIL"):
                    raise RuntimeError("engine error: " + ln)
                continue
            return ln

    def tx(self, s):
        self.p.stdin.write((s + "\n").encode())
        self.p.stdin.flush()

    def cmd(self, s):
        self.tx(s)
        r = self.rd()
        if not r.startswith("OK"):
            raise RuntimeError(f"{s[:40]}: {r}")
        return r

    def seq(self, toks, ck=()):
        self.tx(f"SEQ {len(toks)} {','.join(map(str, ck)) or '-'} {','.join(map(str, toks))}")
        r = self.rd().split()
        if r[0] != "OK":
            raise RuntimeError(" ".join(r))
        return int(r[1]), r[2]

    def gen_s(self, n, targets=None, stops=()):
        """host-sampled passes (T = 1: MTP off). targets: teacher forcing (pick = target), else argmax.
        Returns per step {top: [(id, logit)...64], lse, pick, lpick} and DONE stats."""
        self.tx(f"GEN S {n} {','.join(map(str, stops)) or '-'}")
        steps, cur = [], None
        while True:
            ln = self.rd()
            if ln.startswith("S "):
                cur = {"top": None, "lse": None}
            elif ln.startswith("K "):
                f = ln.split()
                if f[1] == "0":
                    cur["top"] = [(int(x), float(y)) for x, y in (p.split(":") for p in f[2:])]
            elif ln.startswith("Z "):
                f = ln.split()
                if f[1] == "0":
                    cur["lse"] = float(f[2])
            elif ln == "E":
                i = len(steps)
                pick = targets[i] if targets is not None else cur["top"][0][0]
                cur["pick"] = pick
                steps.append(cur)
                self.tx(f"P 1 {pick}")
            elif ln.startswith("Y "):
                steps[-1]["lpick"] = float(ln.split()[2])
            elif ln.startswith("T"):
                continue
            elif ln.startswith("DONE"):
                return steps, done_stats(ln)
            else:
                raise RuntimeError("unexpected: " + ln[:80])

    def gen_g(self, n, stops=()):
        self.tx(f"GEN G {n} {','.join(map(str, stops)) or '-'}")
        ids = []
        while True:
            ln = self.rd()
            if ln.startswith("T"):
                ids += [int(x) for x in ln.split()[1:]]
            elif ln.startswith("DONE"):
                return ids, done_stats(ln)
            else:
                raise RuntimeError("unexpected: " + ln[:80])

    def close(self):
        try:
            self.tx("QUIT")
            self.p.wait(timeout=30)
        except Exception:
            self.p.kill()


def done_stats(ln):
    f = ln.split()
    return {"n": int(f[1]), "reason": f[2], "prompt_new": int(f[3]), "prompt_ms": float(f[4]), "decode_ms": float(f[5]),
            "passes": int(f[6]), "cached": int(f[9])}


def parse_config(s):
    name, _, rest = s.partition(":")
    env = {}
    for kv in filter(None, rest.split(";") if ";" in rest else rest.split(",")):
        k, _, v = kv.partition("=")
        env[ENV_SHORT.get(k, k)] = v.replace("+", ",")   # scheme lists use + inside a config: K=g32+rot
    return name, env


# ------------------------------------------------------------------ documents
def corpus(name):
    return lzma.open(os.path.join(HERE, "kvq_corpus", name + ".txt.xz")).read().decode()


NEEDLES = [  # (depth, fact, question, answer)
    (0.02, "The vault passphrase of the Okonkwo family is amber-7319.", "What is the vault passphrase of the Okonkwo family?", "amber-7319"),
    (0.25, "Inspector Valdís Rún parked her grey van at pier number 47.", "At which pier number did Inspector Valdís Rún park her grey van?", "47"),
    (0.50, "The secret ingredient in Marguerite Pell's soup is smoked tamarind.", "What is the secret ingredient in Marguerite Pell's soup?", "tamarind"),
    (0.75, "The night train to Castlebrook always leaves from platform 9 at 23:41.", "At what time does the night train to Castlebrook leave?", "23:41"),
    (0.95, "Dr. Ilse Varga keeps her research notes in a red tin labelled Q-882.", "What label is on the red tin where Dr. Ilse Varga keeps her research notes?", "Q-882"),
]
HOPS = [  # two facts at two depths; the question needs both
    ((0.10, "Agent Pelham keeps the spare key in locker 3172."), (0.60, "Locker 3172 is opened with the code heron-58."),
     "Which code opens the locker where Agent Pelham keeps the spare key?", "heron-58"),
    ((0.85, "The blue kettle belongs to the woman who lives in the lighthouse at Rook Point."), (0.35, "The lighthouse at Rook Point is home to Mrs. Odile Fenwick."),
     "What is the name of the owner of the blue kettle?", "Fenwick"),
]
RECALL = [0.10, 0.50, 0.90]   # verbatim recall of the paragraph at this depth
HEAD = "<|im_start|>user\nBelow is a long excerpt from a book, with a few notes added to it. Read it carefully; questions follow at the end.\n\n"


def q_suffix(q):
    return f"\n\n(End of excerpt.)\n\nQuestion: {q}\nAnswer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Doc:
    """chat-wrapped book text with facts inserted at fixed depths of the first N tokens; tokens beyond N continue
    the book (teacher-forced window, greedy reference)"""
    def __init__(self, tok, kind, N, extra):
        self.kind, self.N = kind, N
        text = corpus(kind)
        head = tok.encode(HEAD)
        if kind.startswith("code"):
            ids = head + tok.encode(text, special=False)
            self.ids, self.qa = ids[:N + extra], []
            return
        paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
        inserts = sorted([(d, f) for d, f, _, _ in NEEDLES] + [h for hop in HOPS for h in hop[:2]])
        ids, ii, rec, recall = list(head), 0, list(RECALL), []
        for p in paras:
            while ii < len(inserts) and len(ids) >= inserts[ii][0] * N:
                ids += tok.encode(inserts[ii][1] + "\n\n", special=False); ii += 1
            pt = tok.encode(p.strip() + "\n\n", special=False)
            if rec and len(ids) >= rec[0] * N and len(p.split()) >= 40:
                w = p.split()
                recall.append((rec.pop(0), " ".join(w[:12]), " ".join(w[12:37])))
            ids += pt
            if len(ids) >= N + extra and ii >= len(inserts):
                break
        if len(ids) < N + extra:
            raise SystemExit(f"{kind}: only {len(ids)} tokens, need {N + extra}")
        self.ids = ids[:N + extra]
        self.qa = [("needle", d, q, a) for d, _, q, a in NEEDLES] + [("hop", min(h[0][0], h[1][0]), h[2], h[3]) for h in HOPS]
        self.qa += [("recall", d, f'The excerpt contains a passage that begins: "{s}" Quote the next 25 words of that passage exactly.', cont)
                    for d, s, cont in recall]


# ------------------------------------------------------------------ run
def run_config(a, tok, name, env, docs_plan, out, logf):
    e = Eng(a, env, logf)
    res = {"name": name, "env": env, "ctx": e.ctx, "load_s": round(e.load_s, 1), "tasks": {}}
    for ln in e.log:
        if "kv cache:" in ln or "max_ctx auto" in ln or "buffers" in ln or "[kvq]" in ln:
            res.setdefault("log", []).append(ln)
    log(f"{name}: ready in {e.load_s:.0f} s, ctx {e.ctx}")
    try:
        for kind, N, tasks in docs_plan:
            key = f"{kind}@{N}"
            if N + 300 > e.ctx:
                log(f"{name} {key}: skipped (ctx {e.ctx})"); res["tasks"][key] = {"skipped": f"ctx {e.ctx}"}; continue
            d = DOCS[(kind, N)]
            r = res["tasks"][key] = {}
            t0 = time.time()
            e.cmd("LSE 1")
            if "tf" in tasks:   # cold prefill of N + 1 tokens (checkpoint at N), then W teacher-forced steps
                W = a.window
                e.seq(d.ids[:N + 1])
                steps, st = e.gen_s(W, targets=d.ids[N + 1:N + 1 + W])
                r["tf"] = {"prompt_ms": st["prompt_ms"], "steps": [[s["pick"], round(s["lpick"], 4), round(s["lse"], 4),
                                                                    [[i, round(l, 3)] for i, l in s["top"][:a.topk]]] for s in steps]}
                log(f"{name} {key} tf: prompt {st['prompt_ms'] / 1e3:.1f} s, nll {sum(s['lse'] - s['lpick'] for s in steps) / len(steps):.4f}")
            if "greedy" in tasks:
                e.seq(d.ids[:N + 1])
                steps, st = e.gen_s(a.greedy)
                r["greedy"] = [[s["pick"], [[i, round(l, 3)] for i, l in s["top"][:8]]] for s in steps]
            if "qa" in tasks and d.qa:
                r["qa"] = []
                for typ, depth, q, ans in d.qa:
                    qt = d.ids[:N] + tok.encode(q_suffix(q), special=True)
                    e.seq(qt, ck=[N])
                    ids, st = e.gen_g(48 if typ == "recall" else 24, stops=[IM_END])
                    txt = tok.decode(ids) if hasattr(tok, "decode") else ""
                    r["qa"].append({"type": typ, "depth": depth, "answer": ans, "ids": ids, "text": txt})
            if "speed" in tasks:
                e.cmd("LSE 0")
                e.seq(d.ids[:N + 1])
                ids, st = e.gen_g(a.speed_tokens)
                r["speed"] = {"tokens": st["n"], "decode_ms": st["decode_ms"], "first_ms": st["prompt_ms"],
                              "tok_s": round((st["n"] - 1) / (st["decode_ms"] / 1e3), 2) if st["decode_ms"] > 0 else None}
                log(f"{name} {key} speed: {r['speed']['tok_s']} tok/s")
                e.cmd("LSE 1")
            if "dump" in tasks:
                path = os.path.join(out, f"dump_{name}_{kind}{N}.bin")
                e.seq(d.ids[:N + 1])   # reuses the checkpoint: the cache holds positions 0..N
                e.cmd(f"KVDUMP {path} {N}")
                r["dump"] = path
            r["wall_s"] = round(time.time() - t0, 1)
    except Exception as x:
        res["error"] = str(x)
        log(f"{name}: ERROR {x}")
    finally:
        if env.get("BONSAI_UPSKIP_T") and "error" not in res:   # lossy up-row mask: share of h entries masked (lossy_eval.py)
            try:
                f = e.cmd("USKIP").split()
                res["uskip"] = [int(f[2]), int(f[3])]
                log(f"{name}: up-row mask {int(f[2]) / max(1, int(f[3])) * 100:.1f}% of h entries")
            except Exception as x:
                log(f"{name}: USKIP failed: {x}")
        e.close()
    json.dump(res, open(os.path.join(out, f"{name}.json"), "w"))
    return res


DOCS = {}


def tok_decode(tok, ids):
    try:
        return b"".join(tok.token_bytes(t) for t in ids).decode("utf-8", errors="replace")
    except Exception:
        return ""


def cmd_run(a):
    os.makedirs(a.out, exist_ok=True)
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    tok.decode = lambda ids: tok_decode(tok, ids)
    plan = []
    for item in a.plan.split(";"):   # kind@N:task+task
        kn, _, tasks = item.partition(":")
        kind, _, N = kn.partition("@")
        plan.append((kind, int(N), set(tasks.split("+"))))
    for kind, N, _ in plan:
        if (kind, N) not in DOCS:
            DOCS[(kind, N)] = Doc(tok, kind, N, a.window + 2)
            log(f"doc {kind}@{N}: {len(DOCS[(kind, N)].ids)} tokens, {len(DOCS[(kind, N)].qa)} questions")
    logf = open(os.path.join(a.out, "engine.log"), "a")
    for c in a.configs:
        name, env = parse_config(c)
        if os.path.exists(os.path.join(a.out, f"{name}.json")) and not a.force:
            log(f"{name}: exists, skipped"); continue
        run_config(a, tok, name, env, plan, a.out, logf)


# ------------------------------------------------------------------ dumps, calibration, simulation
def read_dump(path):
    import numpy as np
    with open(path, "rb") as f:
        assert f.read(8) == b"KVDUMP1\n"
        na, KV, HD, n, bits = struct.unpack("<5I", f.read(20))
        x = np.frombuffer(f.read(), dtype=np.float16).astype(np.float32)
    return x.reshape(na, 2, n, KV, HD), bits


def cmd_calib(a):
    import numpy as np
    tok = serve.Tokenizer(serve.gguf_meta(a.model))
    ids = tok.encode(HEAD) + tok.encode(corpus("calib"), special=False)
    ids = ids[:a.n + 1]
    logf = open(a.out + ".log", "a")
    e = Eng(a, {}, logf)
    e.seq(ids, ck=[])
    e.gen_g(1)
    path = a.out + ".dump"
    e.cmd(f"KVDUMP {path} {a.n}")
    e.close()
    x, _ = read_dump(path)
    na, _, n, KV, HD = x.shape
    am = np.abs(x).max(axis=2)   # [layer][k/v][kh][d]
    with open(a.out, "w") as f:
        f.write(f"KVQCAL {na} {KV} {HD} {n}\n")
        for l in range(na):
            for w, kv in (("K", 0), ("V", 1)):
                for kh in range(KV):
                    f.write(f"{w} {l} {kh} " + " ".join(f"{v:.6g}" for v in am[l, kv, kh]) + "\n")
    os.remove(path)
    log(f"calibration: {n} tokens, {na} attention layers -> {a.out}")


LM3 = [-2.1520, -1.3440, -0.7560, -0.2451, 0.2451, 0.7560, 1.3440, 2.1520]
LM4 = [-2.7326, -2.0691, -1.6181, -1.2563, -0.9424, -0.6568, -0.3881, -0.1284, 0.1284, 0.3881, 0.6568, 0.9424, 1.2563, 1.6181, 2.0691, 2.7326]


def hadamard(n=256):
    import numpy as np
    Hm = np.array([[1.0]])
    while Hm.shape[0] < n:
        Hm = np.block([[Hm, Hm], [Hm, -Hm]])
    s = np.array([-1.0 if ((t * 0x9E3779B1) & 0xffffffff) >> 31 else 1.0 for t in range(n)])
    return Hm, s


def sim_quant(x, bits, spec, cal=None, margin=1.0):
    """x [n, KV, HD] float32 -> dequantized, the rules of kv8_kernels.cuh (cal: [KV, HD] absmax)"""
    import numpy as np
    items = spec.split("+")
    rot, lm = "rot" in items, "lm" in items
    g32 = "g32" in items
    n, KV, HD = x.shape
    y = x.copy()
    cf = None
    if "chan" in items:
        cf = np.maximum(cal, 1e-6) * margin / 127.0
    elif "tokchan" in items:
        sq = np.sqrt(np.maximum(cal, 1e-6))
        cf = sq / sq.mean(axis=1, keepdims=True)
    if cf is not None:
        y = y / cf[None]
    Hm, s = hadamard(HD)
    if rot:
        y = (y * s) @ Hm.T / 16.0
    L = 1 << bits
    g = y.reshape(n, KV, 8, 32) if g32 else y.reshape(n, KV, 1, HD)
    if "tensor" in items or "head" in items or "chan" in items:
        if "chan" in items:
            sc = np.ones((1, KV, 1, 1))
        else:
            mh = cal.max(axis=1)
            mh = np.full(KV, mh.max()) if "tensor" in items else mh
            sc = (mh * margin / 127.0).reshape(1, KV, 1, 1)
    elif lm:
        sc = np.sqrt((g * g).mean(axis=3, keepdims=True))
    else:
        sc = np.abs(g).max(axis=3, keepdims=True) / (127.0 if bits == 8 else (L - 1) * 0.5)
    sc = np.where(sc > 0, sc, 1.0)
    z = g / sc
    if bits == 8:
        q = np.clip(np.rint(z), -127, 127)
    elif not lm:
        q = np.clip(np.rint(z + (L - 1) * 0.5), 0, L - 1) - (L - 1) * 0.5
    else:
        cb = np.array(LM3 if bits == 3 else LM4)
        q = cb[np.abs(z[..., None] - cb).argmin(axis=-1)]
    d = (q * sc).reshape(n, KV, HD)
    if rot:
        d = (d @ Hm) / 16.0 * s
    if cf is not None:
        d = d * cf[None]
    return d


def cmd_sim(a):
    import numpy as np
    ref, _ = read_dump(a.ref)
    cal = None
    if a.cal:
        lines = open(a.cal).read().split("\n")
        na, KV, HD = map(int, lines[0].split()[1:4])
        cal = np.zeros((na, 2, KV, HD), np.float32)
        for ln in lines[1:]:
            if ln.strip():
                f = ln.split()
                cal[int(f[1]), int(f[0] == "V"), int(f[2])] = np.array(f[3:], np.float32)
    rows = []
    for c in a.configs:
        name, env = parse_config(c)
        kbits = int(env.get("BONSAI_KV", 16))
        if kbits not in (8, 4, 3):
            continue
        vbits = int(env.get("BONSAI_KV_V", kbits))
        dump = os.path.join(a.dir, f"dump_{name}_{a.doc}.bin")
        eng = read_dump(dump)[0] if os.path.exists(dump) else None
        for l in range(ref.shape[0]):
            for kv, side in ((0, "K"), (1, "V")):
                bits = vbits if kv else kbits
                spec = env.get("BONSAI_KVQ_" + side, "tok" if bits == 8 else "g32").replace(",", "+")
                if cal is None and any(k in spec.split("+") for k in ("tensor", "head", "chan", "tokchan")):
                    continue
                x = ref[l, kv]
                s = sim_quant(x, bits, spec, None if cal is None else cal[l, kv], float(env.get("BONSAI_KVQ_MARGIN", 1)))
                den = float((x * x).sum()) or 1.0
                r = {"config": name, "layer": l, "side": side, "sim_relmse": float(((s - x) ** 2).sum() / den)}
                if eng is not None:
                    y = eng[l, kv]
                    r["eng_relmse"] = float(((y - x) ** 2).sum() / den)
                    r["eng_vs_sim_relmse"] = float(((y - s) ** 2).sum() / den)
                rows.append(r)
    json.dump(rows, open(os.path.join(a.dir, f"sim_{a.doc}.json"), "w"), indent=0)
    for r in rows:
        print(f"{r['config']:16s} L{r['layer']} {r['side']}  sim {r['sim_relmse']:.3e}  engine {r.get('eng_relmse', float('nan')):.3e}  engine-vs-sim {r.get('eng_vs_sim_relmse', float('nan')):.2e}")


# ------------------------------------------------------------------ report
def nll(step):
    return step[2] - step[1]


def kl_top(p_top, q_top, lse_p, lse_q):
    """KL(p || q) over p's top-64 ids; an id missing from q's top-64 gets q's lowest listed logit (a lower bound on
    the true q logit's KL contribution... reported as approximate)"""
    import math
    qd = dict(q_top)
    qmin = min(l for _, l in q_top)
    kl = 0.0
    for i, l in p_top:
        lp = l - lse_p
        lq = qd.get(i, qmin) - lse_q
        kl += math.exp(lp) * (lp - lq)
    return kl


def copyable(ids, i, n=4):
    """target ids[i] is predictable by copying: the n tokens before it occurred earlier followed by the same token"""
    if i < n or i >= len(ids):
        return False
    key = tuple(ids[i - n:i])
    for j in range(n, i - n):
        if ids[j] == ids[i] and tuple(ids[j - n:j]) == key:
            return True
    return False


def _w(x):
    return [w.strip('".,;:!?“”‘’\'()[]_*-').lower() for w in x.split() if w.strip('".,;:!?“”‘’\'()[]_*-')]


def recall_words(want, got):
    """longest run of the expected continuation's words, from its start, found anywhere in the answer (the model
    often repeats the given opening first, or adds quotes / ellipses)"""
    w, g = _w(want), _w(got)
    best = 0
    for st in range(len(g)):
        k = 0
        while k < len(w) and st + k < len(g) and g[st + k] == w[k]:
            k += 1
        best = max(best, k)
    return best


def block_ci(dns, block=128, n_boot=2000, seed=1):
    """95% interval of the mean NLL difference by a moving-block bootstrap (adjacent tokens are correlated, so
    resampling single tokens would be too optimistic): resample whole blocks of `block` consecutive positions"""
    import random
    m = len(dns)
    if m < 2 * block:
        block = max(1, m // 4)
    starts = list(range(0, m - block + 1))
    nb = max(1, m // block)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        tot = 0.0
        for _ in range(nb):
            st = rng.choice(starts)
            tot += sum(dns[st:st + block])
        means.append(tot / (nb * block))
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


def task_metrics(t, bt, key):
    """metrics of one config's task vs fp16's same task (raw numbers)"""
    import math
    r = {}
    if "tf" in t and "tf" in bt:
        s, b = t["tf"]["steps"], bt["tf"]["steps"]
        m = min(len(s), len(b))
        n_q = sum(nll(x) for x in s[:m]) / m
        n_b = sum(nll(x) for x in b[:m]) / m
        clear = [i for i in range(m) if len(b[i][3]) > 1 and b[i][3][0][1] - b[i][3][1][1] >= 0.1]   # fp16's top-2 gap >= 0.1
        dns = [nll(s[i]) - nll(b[i]) for i in range(m)]
        lo, hi = block_ci(dns)
        N = int(key.split("@")[1])
        if key not in DOC_IDS and TOK is not None:
            try:
                DOC_IDS[key] = Doc(TOK, key.split("@")[0], N, m + 2).ids
            except Exception:
                DOC_IDS[key] = None
        doc_ids = DOC_IDS.get(key)
        if doc_ids is not None and len(doc_ids) < N + 1 + m:   # rebuilt doc shorter than the scored window: skip the copyable split
            doc_ids = None
        cp, oth = [], []
        for i in range(m):
            (cp if doc_ids is not None and copyable(doc_ids, N + 1 + i) else oth).append(dns[i])
        r.update(W=m, nll=n_q, ppl=(math.exp(n_q - n_b) - 1) * 100, ppl_lo=(math.exp(lo) - 1) * 100, ppl_hi=(math.exp(hi) - 1) * 100,
                 agree=sum(s[i][3][0][0] == b[i][3][0][0] for i in range(m)) / m * 100,
                 agree_c=sum(s[i][3][0][0] == b[i][3][0][0] for i in clear) / max(1, len(clear)) * 100, n_clear=len(clear),
                 kl=sum(kl_top(b[i][3], s[i][3], b[i][2], s[i][2]) for i in range(m)) / m,
                 d_cp=(sum(cp) / len(cp)) if cp else None, n_cp=len(cp), d_oth=(sum(oth) / len(oth)) if oth else None)
    if "greedy" in t and "greedy" in bt:
        g, gb = t["greedy"], bt["greedy"]
        dv = next((i for i in range(min(len(g), len(gb))) if g[i][0] != gb[i][0]), None)
        r["greedy_n"] = min(len(g), len(gb))
        if dv is not None:
            top = gb[dv][1]
            r["div"], r["div_gap"] = dv, top[0][1] - dict(top).get(g[dv][0], top[-1][1])
    if "qa" in t:
        ok = [q for q in t["qa"] if q["type"] != "recall"]
        r["qa_ok"] = sum(q["answer"].lower() in q["text"].lower() for q in ok)
        r["qa_n"] = len(ok)
        if "qa" in bt:   # items fp16 answered right that this config did not
            bok = {(q["type"], q["depth"]): q["answer"].lower() in q["text"].lower() for q in bt["qa"]}
            r["qa_new_miss"] = [f"{q['type']}@{q['depth']}" for q in ok if bok.get((q["type"], q["depth"])) and q["answer"].lower() not in q["text"].lower()]
        r["recall"] = [recall_words(q["answer"], q["text"]) for q in t["qa"] if q["type"] == "recall"]
    if t.get("speed"):
        r["tok_s"] = t["speed"]["tok_s"]
    if "tf" in t:
        r["prompt_s"] = t["tf"]["prompt_ms"] / 1e3
    return r


def fmt_row(name, key, r):
    f = lambda k, fm: (fm.format(r[k]) if r.get(k) is not None else "-")
    row = [name, key]
    if "nll" in r:
        row += [f"{r['nll']:.4f}", f"{r['ppl']:+.2f} ({r['ppl_lo']:+.2f}..{r['ppl_hi']:+.2f})", f"{r['agree']:.1f}%",
                f"{r['agree_c']:.1f}% ({r['n_clear']})", f"{r['kl']:.4f}", (f"{r['d_cp']:+.4f} ({r['n_cp']})" if r["d_cp"] is not None else "-"),
                f("d_oth", "{:+.4f}")]
    else:
        row += ["-"] * 7
    row.append((f"{r['div']} ({r['div_gap']:.3f})" if "div" in r else f"none/{r['greedy_n']}") if "greedy_n" in r else "-")
    row += [f"{r['qa_ok']}/{r['qa_n']}" + (f" new miss: {','.join(r['qa_new_miss'])}" if r.get("qa_new_miss") else "") if "qa_ok" in r else "-",
            "/".join(map(str, r["recall"])) if r.get("recall") else "-", f("tok_s", "{}"), f("prompt_s", "{:.1f}")]
    return "| " + " | ".join(row) + " |"


HDR = ("| config | doc@N | NLL | PPL Δ% (95% block-bootstrap CI) | top-1 agree | top-1 agree, gap ≥ 0.1 (n) | KL~ | ΔNLL copyable (n) | ΔNLL other "
       "| greedy diverge @ (gap) | QA ok | recall words | tok/s | prompt s |")


def load_dir(d):
    R = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".json") and not f.startswith("sim_"):
            j = json.load(open(os.path.join(d, f)))
            R[j["name"]] = j
    return R


def cmd_report(a):
    R = load_dir(a.dir)
    base = R.get(a.base)
    if not base:
        raise SystemExit(f"no {a.base}.json")
    out = [f"# Quantized K/V cache vs fp16 ({a.dir})" if a.base == "fp16" else f"# Configs vs {a.base} ({a.dir}); 'fp16' in the notes below means {a.base}", "",
           "Per config and document@N: teacher-forced window (W tokens after N): mean NLL and relative PPL change with a",
           "95% moving-block bootstrap interval (128-token blocks), top-1 agreement with fp16 (all, and where fp16's top-2",
           "gap >= 0.1), approx KL (fp16's top-64), NLL change on copyable vs other tokens; greedy: first divergence from",
           "fp16 (fp16's gap there: < 0.1 = near-tie); QA: answers containing the expected string (new misses = right in",
           "fp16, wrong here); recall: words of the passage continuation reproduced; decode tok/s (MTP off), cold prompt s.", ""]
    out += [HDR, "|" + "|".join(["---"] * (HDR.count("|") - 1)) + "|"]
    for name, j in R.items():
        for key, t in j["tasks"].items():
            out.append(fmt_row(name, key, task_metrics(t, base["tasks"].get(key, {}), key)))
    out += ["", "## Engine memory lines", ""]
    for name, j in R.items():
        for ln in j.get("log", []):
            if "kv cache" in ln or "max_ctx auto" in ln:
                out.append(f"- {name}: `{ln.strip()}`")
        if j.get("error"):
            out.append(f"- {name}: ERROR {j['error']}")
    out += ["", "## QA answers (raw)", ""]
    for name, j in R.items():
        for key, t in j["tasks"].items():
            for q in t.get("qa", []):
                out.append(f"- {name} {key} {q['type']}@{q['depth']}: want `{q['answer'][:40]}` got `{q['text'][:80].strip()}`")
    sim = os.path.join(a.dir, "sim_" + (a.sim_doc or "") + ".json")
    if a.sim_doc and os.path.exists(sim):
        out += ["", f"## Reconstruction error per layer ({a.sim_doc}; relative MSE; engine-vs-sim = write-path check)", "",
                "| config | side | " + " | ".join(f"L{l}" for l in range(9)) + " | engine-vs-sim max |", "|" + "---|" * 12]
        rows = json.load(open(sim))
        by = {}
        for r in rows:
            by.setdefault((r["config"], r["side"]), []).append(r)
        for (c, sd), rr in by.items():
            rr.sort(key=lambda r: r["layer"])
            ev = max((r.get("eng_vs_sim_relmse", 0) for r in rr), default=0)
            out.append(f"| {c} | {sd} | " + " | ".join(f"{r.get('eng_relmse', r['sim_relmse']):.2e}" for r in rr) + f" | {ev:.1e} |")
    open(os.path.join(a.dir, "SUMMARY.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


DOC_IDS = {}
TOK = None


def cmd_trend(a):
    """one table per config across context lengths (several run dirs), plus fp16's prompt-time scaling"""
    rows = {}
    pre = {}
    for d in a.dirs:
        if not os.path.isdir(d):
            continue
        R = load_dir(d)
        base = R.get("fp16")
        if not base:
            continue
        for name, j in R.items():
            for key, t in j["tasks"].items():
                if "skipped" in t:
                    continue
                r = task_metrics(t, base["tasks"].get(key, {}), key)
                rows.setdefault(name, []).append((key, int(key.split("@")[1]), os.path.basename(d.rstrip("/")), r))
                if "prompt_s" in r:
                    pre.setdefault(key, {})[name] = r["prompt_s"]
    out = ["# Quantized K/V cache vs fp16 across context lengths", "",
           "Same metrics as SUMMARY.md, one block per config ordered by N, to show whether the differences grow with",
           "context (PPL, KL, top-1, greedy divergence margin, retrieval misses fp16 does not have) and how cold prefill",
           "scales.", ""]
    for name in sorted(rows, key=lambda n: (n != "fp16", n)):
        out += [f"## {name}", "", HDR.replace("| config |", "| run |"), "|" + "|".join(["---"] * (HDR.count("|") - 1)) + "|"]
        for key, N, run, r in sorted(rows[name], key=lambda x: (x[0].split("@")[0], x[1])):
            out.append(fmt_row(run, key, r))
        out.append("")
    out += ["## Cold prefill (s) by context", "", "| doc@N | " + " | ".join(sorted(rows)) + " | fp16 s per 1K tokens |",
            "|" + "---|" * (len(rows) + 2)]
    for key in sorted(pre, key=lambda k: (k.split("@")[0], int(k.split("@")[1]))):
        N = int(key.split("@")[1])
        fp = pre[key].get("fp16")
        out.append(f"| {key} | " + " | ".join(f"{pre[key][n]:.1f}" if n in pre[key] else "-" for n in sorted(rows)) +
                   (f" | {fp / (N / 1024):.2f} |" if fp else " | - |"))
    open(a.out_md, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calib", "run", "sim", "report", "trend"])
    ap.add_argument("--model", default=os.path.expanduser("~/1060/models/Ternary-Bonsai-2-9B-PTQ1_0-repack.gguf"))
    ap.add_argument("--cubin", default=os.path.join(HERE, "bonsai_kernels.cubin"))
    ap.add_argument("--serve", default=os.path.join(HERE, "bonsai_serve"))
    ap.add_argument("--ctx", default="auto")
    ap.add_argument("--out", default="kvq_runs/x")
    ap.add_argument("--dir", default=None)
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--plan", default="prose@8192:tf+greedy+qa+speed")
    ap.add_argument("--window", type=int, default=256)
    ap.add_argument("--greedy", type=int, default=128)
    ap.add_argument("--speed-tokens", type=int, default=128)
    ap.add_argument("--topk", type=int, default=64)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--ref", default=None)
    ap.add_argument("--cal", default=None)
    ap.add_argument("--doc", default="prose2048")
    ap.add_argument("--sim-doc", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dirs", nargs="*", default=[])
    ap.add_argument("--out-md", default="TREND.md")
    ap.add_argument("--base", default="fp16", help="report: the reference config's name")
    a = ap.parse_args()
    if a.cmd == "run":
        cmd_run(a)
    elif a.cmd == "calib":
        cmd_calib(a)
    elif a.cmd == "sim":
        cmd_sim(a)
    else:
        global TOK
        if a.model and os.path.exists(a.model):   # document ids for the copyable-token split (built per doc@N on use)
            TOK = serve.Tokenizer(serve.gguf_meta(a.model))
        cmd_trend(a) if a.cmd == "trend" else cmd_report(a)


if __name__ == "__main__":
    main()
