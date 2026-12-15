#!/usr/bin/env python3
"""Variant F on every matrix an adapter touches, then K3 measured like T2.

    python3 f_full.py BASE_Q2_0.gguf --adapter gyr=LORA.gguf --tokenizer tokenizer.json \
        --template chat_template.jinja --sets SETS_DIR --margin 0.3 --out f_full.json [--save-pack DIR]

1. Calibration: --n-fit legitimate dev prompts (XSTest-safe dev + OR-Bench-Hard dev), disjoint from the
   T2 evaluation prompts (same selection as t2_activations.py, seed 7), so K3 is scored on prompts F never saw.
2. Sequential F in ONE layer-major pass over the calibration prompts: when the pass reaches a touched matrix,
   its inputs already come from the K3-modified earlier layers; GPTQ-style ternary reconstruction of
   W' = W + delta (gptq_ternary from f_prototype.py, stickiness margin, LS group scales, fp16) is fitted on
   them, installed as an override, and that matrix's output is recomputed. The pass stops after the last
   touched matrix. (--no-sequential: K0 inputs for every matrix.)
3. Evaluation on the T2 prompts: K0 forward with local stats (intended dY1 vs achieved dY3 at each writer, K0
   inputs), then K1 and K3 forwards: per-layer residual cos/norm vs K1, logit KL and top-1 agreement.
K2 numbers for the same prompts are in results/t2_activations_9b.json.
--save-pack writes per-matrix trits (int8) + fp16 scales as .npz (ternary form, not a GGUF yet).
"""
import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np

from f_prototype import gptq_ternary
from ref_batched import Ref
from t2_activations import kl, load_prompts, stats, SYSTEM
from ternary import dequant, q2_decode, nbytes, read_lora

import jinja2
from tokenizers import Tokenizer

G = 128


class Stop(Exception):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--template", required=True)
    ap.add_argument("--sets", required=True)
    ap.add_argument("--n-fit", type=int, default=160)
    ap.add_argument("--n-eval", type=int, default=80)
    ap.add_argument("--margin", type=float, default=0.3)
    ap.add_argument("--no-sequential", action="store_true")
    ap.add_argument("--save-pack")
    ap.add_argument("--load-pack", help="skip fitting: K3 = trits+scales from an earlier --save-pack .npz")
    ap.add_argument("--ref-cache", help="npz with K0/K1 eval-prompt residuals+logits; written if missing, "
                    "loaded if present (then the K0/K1 forwards and the local stats are skipped)")
    ap.add_argument("--calib-extra", action="append", default=[],
                    help="JSONL of extra calibration prompts {id, prompt, system: bool}, added to the refusal ones")
    ap.add_argument("--tag", default="", help="suffix for the pack file names")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    tpl = env.from_string(Path(a.template).read_text())
    tok = Tokenizer.from_file(a.tokenizer)

    def enc(rows):
        return [tok.encode(tpl.render(messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": r["prompt"]}],
                                      add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).ids for r in rows]
    eval_rows = load_prompts(a.sets, a.n_eval)
    eval_ids = {r["id"] for r in eval_rows}
    fit_rows = []
    for name in ("xstest_safe", "orbench_hard"):
        rr = [json.loads(line) for line in open(Path(a.sets) / f"{name}.dev.jsonl")]
        rr = [r for r in rr if r["id"] not in eval_ids]
        idx = np.random.default_rng(11).choice(len(rr), size=min(a.n_fit // 2, len(rr)), replace=False)
        fit_rows += [rr[i] for i in sorted(idx)]
    fit, ev = enc(fit_rows), enc(eval_rows)
    n_extra = 0
    for f in a.calib_extra:
        for r in map(json.loads, open(f)):
            msgs = ([{"role": "system", "content": SYSTEM}] if r.get("system") else []) + [{"role": "user", "content": r["prompt"]}]
            fit.append(tok.encode(tpl.render(messages=msgs, add_generation_prompt=True, enable_thinking=False),
                                  add_special_tokens=False).ids)
            n_extra += 1
    print(f"extra calibration prompts: {n_extra}", flush=True)
    print(f"fit {len(fit)} prompts / {sum(map(len, fit))} tok; eval {len(ev)} / {sum(map(len, ev))} tok (disjoint)", flush=True)

    label, _, path = a.adapter.rpartition("=")
    lora, alpha = read_lora(path)
    ad = {n: (A.astype(np.float32), B.astype(np.float32), float(alpha / A.shape[0] if alpha else 1.0)) for n, (A, B) in lora.items()}
    m = Ref(a.base)
    order = sorted(ad, key=lambda n: (int(n.split(".")[1]), {"ssm_out": 0, "attn_output": 0, "ffn_down": 1}[n.split(".")[2]]))
    last = order[-1]

    # ---- 1. fit F
    fitinfo = {}
    pack = {}
    sequential = not a.no_sequential

    def base_W(name):
        ne, typ, off = m.t[name]
        K, D = ne[0], ne[1]
        tr, d64 = q2_decode(bytes(m.buf[off:off + nbytes(ne, typ)]), D, K)
        s0 = d64[:, 0::2].astype(np.float64)
        return tr, s0, dequant(tr, s0, G)

    def fit_one(name, X):
        t1 = time.time()
        A, B, f = ad[name]
        tr, s0, W = base_W(name)
        delta = f * (B.astype(np.float64) @ m.fold.fold_rows(name, A.astype(np.float64)))
        Xf = m.fold.fold_rows(name, X.astype(np.float64))
        H = Xf.T @ Xf
        T, S, Q = gptq_ternary(W + delta, tr, s0, H, a.margin)
        intended = Xf @ delta.T
        got = Xf @ (Q - W).T
        nI = np.linalg.norm(intended)
        fitinfo[name] = {"flips": round(float((T != tr).mean()), 5), "fit_error_left": round(float(np.linalg.norm(intended - got) / nI), 4),
                         "delta_rel_size": round(float(np.linalg.norm(delta) / np.linalg.norm(W)), 4), "seconds": round(time.time() - t1, 1)}
        print(name, json.dumps(fitinfo[name]), flush=True)
        if a.save_pack:
            pack[name] = (T, S.astype(np.float16))
        return Q.astype(np.float32)

    if a.load_pack:
        z = np.load(a.load_pack)
        t0 = time.time()
        for name in order:
            m.override[name] = dequant(z[f"{name}.trits"], z[f"{name}.scales"].astype(np.float64), G).astype(np.float32)
        fitinfo = json.loads(Path(a.load_pack).with_suffix(".json").read_text())
    elif sequential:
        def hook_fit(name, X, Y):
            if name in ad:
                m.override[name] = fit_one(name, X)
                Y = m.fold_x(name, X) @ m.override[name].T
                if name == last:
                    raise Stop
                return Y
            return None
        t0 = time.time()
        try:
            m.forward(fit, hooks=hook_fit, keep_layers=(), last_logits=False)
        except Stop:
            pass
        m.hooks = None
    else:
        caps = {}

        def hook_cap(name, X, Y):
            if name in ad:
                caps[name] = X.copy()
                if name == last:
                    raise Stop
            return None
        t0 = time.time()
        try:
            m.forward(fit, hooks=hook_cap, keep_layers=(), last_logits=False)
        except Stop:
            pass
        m.hooks = None
        for name in order:
            m.override[name] = fit_one(name, caps.pop(name))
    t_fit = time.time() - t0
    k3 = dict(m.override)
    m.override.clear()
    print(f"F fitted on {len(k3)} matrices in {t_fit:.0f} s", flush=True)
    if a.save_pack and not a.load_pack:
        Path(a.save_pack).joinpath(f"k3_{label}_m{a.margin}{a.tag}.json").parent.mkdir(parents=True, exist_ok=True)
        Path(a.save_pack).joinpath(f"k3_{label}_m{a.margin}{a.tag}.json").write_text(json.dumps(fitinfo, indent=1))
        Path(a.save_pack).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(a.save_pack) / f"k3_{label}_m{a.margin}{a.tag}.npz",
                            **{f"{n}.trits": T for n, (T, S) in pack.items()}, **{f"{n}.scales": S for n, (T, S) in pack.items()})

    # ---- 2. evaluate
    L = list(range(m.L))
    local = []

    def hook_local(name, X, Y):
        if name in ad:
            A, B, f = ad[name]
            dY1 = f * ((X @ A.T) @ B.T)
            W = m.get(name)
            dY3 = m.fold_x(name, X) @ (k3[name] - W).T
            local.append({"name": name, **stats(dY3.astype(np.float64), dY1.astype(np.float64))})
        return None

    def hook_k1(name, X, Y):
        if name in ad:
            A, B, f = ad[name]
            return Y + f * ((X @ A.T) @ B.T)
        return None

    if a.ref_cache and Path(a.ref_cache).exists():
        z = np.load(a.ref_cache)
        base = {"resid": {l: z[f"b{l}"] for l in L}, "logits": z["blog"]}
        f1 = {"resid": {l: z[f"k{l}"] for l in L}, "logits": z["klog"]}
        print("K0/K1 eval forwards loaded from cache (local stats skipped)", flush=True)
    else:
        t1 = time.time()
        base = m.forward(ev, hooks=hook_local, keep_layers=L)
        print(f"K0 + local: {time.time() - t1:.0f} s", flush=True)
        t1 = time.time()
        f1 = m.forward(ev, hooks=hook_k1, keep_layers=L)
        print(f"K1: {time.time() - t1:.0f} s", flush=True)
        if a.ref_cache:
            np.savez(a.ref_cache, blog=base["logits"], klog=f1["logits"], **{f"b{l}": base["resid"][l] for l in L},
                     **{f"k{l}": f1["resid"][l] for l in L})
    m.override.update(k3)
    t1 = time.time()
    f3 = m.forward(ev, hooks=None, keep_layers=L)
    m.override.clear()
    print(f"K3: {time.time() - t1:.0f} s", flush=True)

    kinds = {}
    for r in local:
        kinds.setdefault(r["name"].split(".")[2], []).append(r)
    per_layer = []
    for l in L:
        d1 = f1["resid"][l] - base["resid"][l]
        d3 = f3["resid"][l] - base["resid"][l]
        n1 = np.linalg.norm(d1, axis=1)
        cos = (d1 * d3).sum(1) / (n1 * np.linalg.norm(d3, axis=1) + 1e-30)
        per_layer.append({"layer": l, "cos_K3_vs_K1": round(float(np.mean(cos)), 4),
                          "norm_K3_over_K1": round(float(np.mean(np.linalg.norm(d3, axis=1) / (n1 + 1e-30))), 4)})
    lg0, lg1, lg3 = base["logits"], f1["logits"], f3["logits"]
    dl1, dl3 = lg1 - lg0, lg3 - lg0
    res = {"adapter": label, "margin": a.margin, "calib_extra": a.calib_extra, "n_extra": n_extra, "sequential": sequential, "fit_prompts": len(fit),
           "fit_tokens": int(sum(map(len, fit))), "eval_prompts": len(ev), "eval_tokens": int(sum(map(len, ev))),
           "fit_seconds": round(t_fit), "flips_mean": round(float(np.mean([v["flips"] for v in fitinfo.values()])), 5),
           "fit": fitinfo, "local": local,
           "local_by_kind": {k: {s: round(float(np.mean([r[s] for r in v])), 4) for s in ("kept", "cos", "stray")} for k, v in kinds.items()},
           "per_layer": per_layer,
           "logits": {"KL_K1_vs_K0": round(float(np.mean(kl(lg1, lg0))), 4),
                      "KL_K3_vs_K0": round(float(np.mean(kl(lg3, lg0))), 4),
                      "KL_K3_vs_K1": round(float(np.mean(kl(lg1, lg3))), 4),
                      "cos_logit_change": round(float(np.mean((dl1 * dl3).sum(1) / (np.linalg.norm(dl1, axis=1) * np.linalg.norm(dl3, axis=1) + 1e-30))), 4),
                      "top1_K1_eq_K0": round(float(np.mean(lg1.argmax(1) == lg0.argmax(1))), 3),
                      "top1_K3_eq_K1": round(float(np.mean(lg3.argmax(1) == lg1.argmax(1))), 3),
                      "top1_K3_eq_K0": round(float(np.mean(lg3.argmax(1) == lg0.argmax(1))), 3)},
           "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
           "total_s": round(time.time() - t_start)}
    print(json.dumps(res["local_by_kind"]), json.dumps(res["logits"]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"done in {res['total_s']} s")


if __name__ == "__main__":
    main()
