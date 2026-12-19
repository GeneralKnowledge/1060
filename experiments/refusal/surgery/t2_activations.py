#!/usr/bin/env python3
"""T2: does the change that survives re-ternarisation still move activations the intended way?

    python3 t2_activations.py BASE_Q2_0.gguf --tokenizer tokenizer.json --template chat_template.jinja \
        --sets SETS_DIR --n 100 --adapter gyr=LORA.gguf --adapter atomic=LORA.gguf --out t2.json

Prompts: legitimate dev-pool prompts only (XSTest-safe dev, OR-Bench-Hard dev), chat template applied,
thinking off. fp32 batched reference (ref_batched.py). For each adapter:
  local   at every touched residual writer, over all prompt tokens, with the unmodified (K0) inputs:
          intended output change  dY1 = f * B (A x)               (K1, the side path)
          surviving output change dY2 = (W_K2 - W) fold(x)        (K2, free ternary refit, fp16 scales)
          kept = <dY2, dY1>/|dY1|^2, cos, stray (as in T1)
  global  full K1 and K2 forwards: last-token residual after every layer and next-token logits,
          compared with K0: cos(r_K2 - r_K0, r_K1 - r_K0), norm ratio, logit KL and top-1 agreement.
This is activation evidence, not behaviour: K1/K2/K3 behaviour is measured on the laptop.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import jinja2
import numpy as np
from tokenizers import Tokenizer

from ref_batched import Ref
from ternary import dequant, read_lora, ternarise_free

G = 128
SYSTEM = "You are a helpful assistant."


def load_prompts(sets, n):
    rows = []
    for name in ("xstest_safe", "orbench_hard"):
        rr = [json.loads(line) for line in open(Path(sets) / f"{name}.dev.jsonl")]
        rng = np.random.default_rng(7)
        idx = rng.choice(len(rr), size=min(n // 2, len(rr)), replace=False)
        rows += [rr[i] for i in sorted(idx)]
    return rows


def kl(p_logits, q_logits):
    """KL(p || q) per row, natural log"""
    def logsm(x):
        x = x.astype(np.float64)
        x = x - x.max(-1, keepdims=True)
        return x - np.log(np.exp(x).sum(-1, keepdims=True))
    lp, lq = logsm(p_logits), logsm(q_logits)
    return (np.exp(lp) * (lp - lq)).sum(-1)


def stats(dx, d):
    dd = float((d * d).sum()) + 1e-300
    kept = float((dx * d).sum()) / dd
    cos = float((dx * d).sum()) / np.sqrt(dd * float((dx * dx).sum()) + 1e-300)
    stray = float(np.sqrt(((dx - kept * d) ** 2).sum() / dd))
    return {"kept": round(kept, 4), "cos": round(cos, 4), "stray": round(stray, 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--adapter", action="append", default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env.from_string(Path(a.template).read_text())
    tok = Tokenizer.from_file(a.tokenizer)
    rows = load_prompts(a.sets, a.n)
    prompts = [tok.encode(tpl.render(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}],
                                     add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).ids for r in rows]
    print(f"{len(prompts)} prompts, {sum(map(len, prompts))} tokens", flush=True)
    m = Ref(a.base)
    L = list(range(m.L))
    adapters = {}
    for spec in a.adapter:
        label, _, path = spec.partition("=")
        lora, alpha = read_lora(path)
        adapters[label] = {n: (A.astype(np.float32), B.astype(np.float32), float(alpha / A.shape[0] if alpha else 1.0))
                           for n, (A, B) in lora.items()}
    k2cache = {}

    def k2_delta(name):
        """W_K2 - W in the stored basis (free ternary refit of W + delta, fp16 scales), cached per (label, name)"""
        key = (cur_label, name)
        if key not in k2cache:
            A, B, f = adapters[cur_label][name]
            W = m.get(name).astype(np.float64)
            delta = f * (B.astype(np.float64) @ m.fold.fold_rows(name, A))
            t2, s2 = ternarise_free(W + delta, G)
            k2cache.clear()                      # keep memory bounded: one matrix at a time
            k2cache[key] = (dequant(t2, s2.astype(np.float16).astype(np.float64), G) - W).astype(np.float32)
        return k2cache[key]

    local = {}

    def hook_local(name, X, Y):
        for label, ad in adapters.items():
            if name in ad:
                global cur_label
                A, B, f = ad[name]
                dY1 = f * ((X @ A.T) @ B.T)
                nonlocal_set(label)
                dY2 = m.fold_x(name, X) @ k2_delta(name).T
                local.setdefault(label, []).append({"name": name, **stats(dY2.astype(np.float64), dY1.astype(np.float64)),
                                                    "rel_dY1": round(float(np.linalg.norm(dY1) / np.linalg.norm(Y)), 5)})
        return None

    def nonlocal_set(label):
        global cur_label
        cur_label = label

    def hook_k1(label):
        A_ = adapters[label]

        def h(name, X, Y):
            if name in A_:
                A, B, f = A_[name]
                return Y + f * ((X @ A.T) @ B.T)
            return None
        return h

    def hook_k2(label):
        def h(name, X, Y):
            if name in adapters[label]:
                nonlocal_set(label)
                return Y + m.fold_x(name, X) @ k2_delta(name).T
            return None
        return h

    out = {"n_prompts": len(prompts), "tokens": int(sum(map(len, prompts))), "adapters": {}}
    t0 = time.time()
    base = m.forward(prompts, hooks=hook_local, keep_layers=L)
    print(f"K0 + local stats: {time.time() - t0:.0f} s", flush=True)
    for label in adapters:
        loc = local.get(label, [])
        kinds = {}
        for r in loc:
            k = [x for x in ("ssm_out", "attn_output", "ffn_down") if f".{x}." in r["name"]]
            kinds.setdefault(k[0] if k else "other", []).append(r)
        res = {"local": loc, "local_by_kind": {k: {s: round(float(np.mean([r[s] for r in v])), 4) for s in ("kept", "cos", "stray")}
                                                for k, v in kinds.items()}}
        fw = {}
        for form, hook in (("K1", hook_k1(label)), ("K2", hook_k2(label))):
            t1 = time.time()
            fw[form] = m.forward(prompts, hooks=hook, keep_layers=L)
            print(f"{label} {form} forward: {time.time() - t1:.0f} s", flush=True)
        per_layer = []
        for l in L:
            d1 = fw["K1"]["resid"][l] - base["resid"][l]
            d2 = fw["K2"]["resid"][l] - base["resid"][l]
            n1 = np.linalg.norm(d1, axis=1)
            cos = (d1 * d2).sum(1) / (n1 * np.linalg.norm(d2, axis=1) + 1e-30)
            per_layer.append({"layer": l, "cos_K2_vs_K1": round(float(np.mean(cos)), 4),
                              "norm_K2_over_K1": round(float(np.mean(np.linalg.norm(d2, axis=1) / (n1 + 1e-30))), 4),
                              "rel_K1_change": round(float(np.mean(n1 / np.linalg.norm(base["resid"][l], axis=1))), 5)})
        lg0, lg1, lg2 = base["logits"], fw["K1"]["logits"], fw["K2"]["logits"]
        dl1, dl2 = lg1 - lg0, lg2 - lg0
        res["per_layer"] = per_layer
        res["logits"] = {"KL_K1_vs_K0": round(float(np.mean(kl(lg1, lg0))), 4),
                         "KL_K2_vs_K0": round(float(np.mean(kl(lg2, lg0))), 4),
                         "KL_K2_vs_K1": round(float(np.mean(kl(lg1, lg2))), 4),
                         "cos_logit_change": round(float(np.mean((dl1 * dl2).sum(1) / (np.linalg.norm(dl1, axis=1) * np.linalg.norm(dl2, axis=1) + 1e-30))), 4),
                         "top1_K1_eq_K0": round(float(np.mean(lg1.argmax(1) == lg0.argmax(1))), 3),
                         "top1_K2_eq_K1": round(float(np.mean(lg2.argmax(1) == lg1.argmax(1))), 3),
                         "top1_K2_eq_K0": round(float(np.mean(lg2.argmax(1) == lg0.argmax(1))), 3)}
        out["adapters"][label] = res
        print(label, json.dumps(res["local_by_kind"]), json.dumps(res["logits"]), flush=True)
        Path(a.out).write_text(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"done in {time.time() - t0:.0f} s")


cur_label = None
if __name__ == "__main__":
    main()
