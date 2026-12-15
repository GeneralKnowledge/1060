#!/usr/bin/env python3
"""M1 offline indexer study: how well can a training-free block selector keep Bonsai-9B's attention?

Input: dumps from dump_attn (post-RoPE Q, K, V of the 8 full-attention layers, fp16) for the frozen prompt set
(build_prompts.py), including the dense model's own greedy answer. For sampled query positions it compares dense
attention with attention restricted to selected 4-token blocks (Qwen4 QSA granularity; one selection per layer,
shared by all 16 heads, plus the unfinished tail block), at budgets of 512/1024/2048/4096 tokens.

Selectors (no training):
  oracle   blocks with the most true attention mass summed over heads (upper bound for any shared selector)
  meank    Qwen4's indexer form with the model's own queries: sum_h relu(q_h . mean_k_block) over heads
  meansm   per-head softmax over blocks of q_h . mean_k_block / sqrt(d), summed over heads
  quest    per-head softmax over per-block upper bounds sum_d max(q_d min_d, q_d max_d) (Quest-style), summed
  recent   the most recent tokens only (sliding window; the trivial baseline)
Metrics per layer and query: captured mass (per head), attention-output relative L2 error (per head and over the
concatenated heads), and evidence coverage: for planted facts, whether every fact token is selected at the queries
that produce the answer (question tail + generated answer), overall and restricted to heads that actually attend to
the fact (dense mass on the fact span >= 0.05).
Usage: analyze.py DUMPDIR PROMPTS.json --out results.json [--nrand 96] [--tail 32]
"""
import argparse, json, os, sys
import numpy as np

H, G, D, BS = 16, 4, 256, 4
BUDGETS = (512, 1024, 2048, 4096)
METHODS = ("oracle", "meank", "meansm", "quest", "recent", "oracle_g", "meansm_g", "meansm_gs")


def load(d, L, T):
    q = np.fromfile(f"{d}/L{L}_q.f16", np.float16).astype(np.float32).reshape(T, H, D)
    k = np.fromfile(f"{d}/L{L}_k.f16", np.float16).astype(np.float32).reshape(T, G, D)
    v = np.fromfile(f"{d}/L{L}_v.f16", np.float16).astype(np.float32).reshape(T, G, D)
    return q, k, v


def softmax(x, axis=-1):
    m = x.max(axis=axis, keepdims=True); e = np.exp(x - m); return e / e.sum(axis=axis, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump"); ap.add_argument("prompts"); ap.add_argument("--out", required=True)
    ap.add_argument("--nrand", type=int, default=96); ap.add_argument("--tail", type=int, default=32)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    P = json.load(open(a.prompts))
    R = {}
    for it in P["items"]:
        name = it["name"]
        if a.only and name not in a.only.split(","):
            continue
        d = os.path.join(a.dump, name)
        if not os.path.exists(f"{d}/meta.txt"):
            print(f"{name}: no dump"); continue
        meta = dict(l.split()[:2] for l in open(f"{d}/meta.txt") if l.startswith(("tokens", "gen")))
        T = os.path.getsize(f"{d}/L3_q.f16") // (2 * H * D)   # prompt + the generated tokens that were fed back
        ngen = int(meta.get("gen", 0))
        Tp = int(meta["tokens"])
        rng = np.random.default_rng(0)
        answer_q = list(range(Tp - a.tail, T))   # question tail + every fed-back answer token
        answer_q = [t for t in answer_q if t < T]
        r0 = min(4096, Tp // 2)
        rand_q = sorted(rng.choice(np.arange(r0, Tp - a.tail), size=min(a.nrand, Tp - a.tail - r0), replace=False).tolist())
        queries = [(t, "answer") for t in answer_q] + [(t, "random") for t in rand_q]
        spans = it.get("fact_spans", [])
        res = {m: {b: {"mass": [], "err_head": [], "err_layer": [], "cov_all": [], "cov_heads": [], "cov_heads_n": 0} for b in BUDGETS} for m in METHODS}
        for L in (3, 7, 11, 15, 19, 23, 27, 31):
            q, k, v = load(d, L, T)
            NB = T // BS
            kbf = k[:NB * BS].reshape(NB, BS, G, D)
            KM, KMIN, KMAX = kbf.mean(1), kbf.min(1), kbf.max(1)          # [NB, G, D], once per layer
            kT = np.ascontiguousarray(k.transpose(1, 0, 2))               # [G, T, D]
            vT = np.ascontiguousarray(v.transpose(1, 0, 2))
            for t, kind in queries:
                n = t + 1
                nb = n // BS
                tail0 = nb * BS
                qg = q[t].reshape(G, H // G, D)                             # heads grouped by their KV head
                s = np.einsum("gqd,gtd->gqt", qg, kT[:, :n]).reshape(H, n) / np.sqrt(D)
                p = softmax(s)
                vh = vT[:, :n]                                              # [G, n, D]
                o = np.einsum("gqt,gtd->gqd", p.reshape(G, H // G, n), vh).reshape(H, D)
                if nb == 0:
                    continue
                pb = p[:, :nb * BS].reshape(H, nb, BS).sum(-1)
                sm = np.einsum("gqd,bgd->gqb", qg, KM[:nb]).reshape(H, nb) / np.sqrt(D)
                ub = (np.maximum(np.einsum("gqd,bgd->gqbd", qg, KMIN[:nb]), np.einsum("gqd,bgd->gqbd", qg, KMAX[:nb])).sum(-1)).reshape(H, nb) / np.sqrt(D)
                scores = {"oracle": pb.sum(0), "meank": np.maximum(sm * np.sqrt(D), 0).sum(0),
                          "meansm": softmax(sm).sum(0), "quest": softmax(ub).sum(0), "recent": np.arange(nb, dtype=np.float64),
                          "oracle_g": pb.reshape(G, H // G, nb).sum(1), "meansm_g": softmax(sm).reshape(G, H // G, nb).sum(1)}
                gs = scores["meansm_g"].copy(); gs[:, 0] = 1e300; gs[:, max(0, nb - 16):] = 1e300
                scores["meansm_gs"] = gs
                fact_tok = [list(range(s0, s1)) for s0, s1 in spans if s1 <= tail0]
                fact_mass = [p[:, s0:s1].sum(1) for s0, s1 in spans if s1 <= tail0]
                for m in METHODS:
                    for B in BUDGETS:
                        kb_n = min(nb, B // BS)
                        sc = scores[m] if scores[m].ndim == 2 else scores[m][None]
                        gm = np.zeros((sc.shape[0], n), bool)
                        for gi in range(sc.shape[0]):
                            sel = np.argpartition(-sc[gi], kb_n - 1)[:kb_n] if kb_n < nb else np.arange(nb)
                            gm[gi, (sel[:, None] * BS + np.arange(BS)).ravel()] = True
                        gm[:, tail0:] = True
                        hm = np.repeat(gm, H // sc.shape[0], axis=0)            # [H, n]
                        mask = gm.all(0)                                         # evidence must be kept by every group
                        cap = (p * hm).sum(1)
                        ps = np.where(hm, p, 0); ps /= ps.sum(1, keepdims=True)
                        os_ = np.einsum("gqt,gtd->gqd", ps.reshape(G, H // G, n), vh).reshape(H, D)
                        eh = np.linalg.norm(os_ - o, axis=1) / np.maximum(np.linalg.norm(o, axis=1), 1e-9)
                        r = res[m][B]
                        if kind == "random":
                            r["mass"] += cap.tolist(); r["err_head"] += eh.tolist()
                            r["err_layer"].append(float(np.linalg.norm(os_ - o) / np.linalg.norm(o)))
                        else:
                            r.setdefault("mass_ans", []).extend(cap.tolist())
                            r.setdefault("err_layer_ans", []).append(float(np.linalg.norm(os_ - o) / np.linalg.norm(o)))
                            for ft, fm in zip(fact_tok, fact_mass):
                                r["cov_all"].append(bool(mask[ft].all()))
                                heads = np.where(fm >= 0.05)[0]
                                if len(heads):   # every head that attends to the fact keeps all of its tokens
                                    kept = [bool(hm[h, ft].all()) for h in heads]
                                    r["cov_heads"].append(all(kept)); r["cov_heads_n"] += len(heads)
                                    r.setdefault("cov_head_frac", []).extend(kept)
            print(f"{name} L{L} done", flush=True)
        S = {}
        for m in METHODS:
            for B in BUDGETS:
                r = res[m][B]
                f = lambda x, qq: float(np.quantile(x, qq)) if len(x) else None
                S[f"{m}@{B}"] = dict(
                    mass_median=f(r["mass"], 0.5), mass_p5=f(r["mass"], 0.05), mass_p1=f(r["mass"], 0.01),
                    err_head_median=f(r["err_head"], 0.5), err_head_p95=f(r["err_head"], 0.95),
                    err_layer_median=f(r["err_layer"], 0.5), err_layer_p95=f(r["err_layer"], 0.95),
                    ans_mass_p5=f(r.get("mass_ans", []), 0.05), ans_err_layer_p95=f(r.get("err_layer_ans", []), 0.95),
                    ans_err_layer_max=max(r.get("err_layer_ans", [0]) or [0]),
                    fact_cov_all=(sum(r["cov_all"]) / len(r["cov_all"])) if r["cov_all"] else None,
                    fact_cov_attending=(sum(r["cov_heads"]) / len(r["cov_heads"])) if r["cov_heads"] else None,
                    fact_cov_head_frac=(sum(r["cov_head_frac"]) / len(r["cov_head_frac"])) if r.get("cov_head_frac") else None,
                    n_fact_checks=len(r["cov_all"]), n_attending=len(r["cov_heads"]))
        R[name] = dict(tokens=T, prompt_tokens=Tp, gen=ngen, queries=len(queries), summary=S)
        json.dump(R, open(a.out, "w"), indent=1)
    json.dump(R, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
