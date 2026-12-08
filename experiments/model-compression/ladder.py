#!/usr/bin/env python3
"""TinyStories compression ladder: lossless -> exactly-equivalent -> implicit -> lossy.

  python3 ladder.py all --model models/TinyStories-33M --data data/TinyStories-valid.txt --out runs/33m

Stages (each writes JSON into --out, `report` renders REPORT.md):
  stage0    parameter/storage breakdown by part, reference PPL, reference greedy stories
  lossless  per-tensor exact coding (verified round trips), duplicates, exact-rank check,
            low-rank predictor + exact residual, attention gauge rewrite (exactly equivalent)
  lossy     formats x parts: storage, PPL, KL to reference, top-1 and greedy-token agreement,
            prefill/decode time of the numpy engine
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np

import formats
import tsmodel as tm

EOS = 50256


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- data

def load_tokens(args, cfg, split="eval"):
    """Returns (chunks (n, seq), prompts list[list[int]], tokenizer or None).

    Disjoint splits of the validation stories, in file order:
      eval   - the first stories (args.chunks x args.seq tokens)
      calib  - stories after eval + a 50-story gap (args.calib_chunks chunks), used only to
               choose allocations, so final numbers are on held-out text
      prompts for greedy stories come after both."""
    rng = np.random.default_rng(0)
    n_calib = getattr(args, "calib_chunks", 2)
    if args.data is None:  # synthetic run (tests): random ids
        ids = rng.integers(0, cfg.vocab, size=(args.chunks + n_calib) * args.seq + 400)
        a = args.chunks * args.seq
        if split == "calib":
            return ids[a: a + n_calib * args.seq].reshape(n_calib, args.seq), [], None
        chunks = ids[:a].reshape(args.chunks, args.seq)
        prompts = [list(ids[-400 + 20 * i: -400 + 20 * i + 12]) for i in range(args.prompts)]
        return chunks, prompts, None
    tok = tm.load_tokenizer(args.model)
    with open(args.data, encoding="utf-8") as f:
        text = f.read(12_000_000)
    stories = [s.strip() for s in text.split("<|endoftext|>") if len(s.strip()) > 200]

    def take(k, n):
        ids = []
        while len(ids) < n * args.seq:
            ids += tok.encode(stories[k]).ids + [EOS]
            k += 1
        return np.array(ids[: n * args.seq]).reshape(n, args.seq), k
    chunks, k = take(0, args.chunks)
    calib, k2 = take(k + 50, n_calib)
    if split == "calib":
        return calib, [], tok
    prompts = []
    for s in stories[k2 + 50: k2 + 50 + args.prompts]:
        prompts.append(tok.encode(s.split(".")[0] + ".").ids)
    return chunks, prompts, tok


# ---------------------------------------------------------------- eval

def evaluate(model, chunks, prompts, ref=None, gen_tokens=48, tok=None, timing=False):
    nll = n = 0.0
    kl = agree = 0.0
    lp_store = []
    for ci, c in enumerate(chunks):
        lp = tm.log_softmax(model.forward(c))
        nll -= float(np.sum(lp[np.arange(len(c) - 1), c[1:]]))
        n += len(c) - 1
        if ref is None:
            lp_store.append(lp.astype(np.float32))
        else:
            r = ref["lp"][ci].astype(np.float64)
            kl += float(np.sum(np.exp(r) * (r - lp)))
            agree += float(np.sum(np.argmax(r, -1) == np.argmax(lp, -1)))
    res = {"ppl": float(np.exp(nll / n)), "nll": nll / n, "tokens": int(n)}
    gens = [model.generate(p, gen_tokens, eos=EOS) for p in prompts]
    res["gens"] = gens
    if tok is not None:
        res["stories"] = [tok.decode(p) + tok.decode(g) for p, g in zip(prompts, gens)]
    if ref is None:
        res["lp"] = lp_store
    else:
        tot = len(chunks) * chunks.shape[1]
        res["kl"] = kl / tot
        res["top1_agree"] = agree / tot
        same = pref = total = 0
        for a, b in zip(ref["gens"], gens):
            m = 0
            while m < min(len(a), len(b)) and a[m] == b[m]:
                m += 1
            pref += m
            total += len(a)
            same += int(a == b)
        res["greedy_identical"] = f"{same}/{len(gens)}"
        res["greedy_prefix_frac"] = pref / max(1, total)
    if timing:
        res.update(speed(model, chunks[0]))
    return res


def speed(model, ids, decode=32):
    t0 = time.perf_counter()
    model.forward(ids)
    pre = time.perf_counter() - t0
    cache = [None] * model.cfg.layers
    model.forward(ids[:64], cache, 0)
    t0 = time.perf_counter()
    for j in range(decode):
        model.forward(ids[64 + j: 65 + j], cache, 64 + j)
    dec = time.perf_counter() - t0
    return {"prefill_tok_s": len(ids) / pre, "decode_tok_s": decode / dec}


# ---------------------------------------------------------------- stages

def breakdown(cfg, state, path):
    parts = {}
    for k, v in state.items():
        p = tm.part_of(k)
        if p == "buffer":
            continue
        parts.setdefault(p, 0)
        parts[p] += int(v.size)
    tensors = {k: list(v.shape) for k, v in state.items()}
    hashes = {}
    for k, v in state.items():
        hashes.setdefault(hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest(), []).append(k)
    dup = [ks for ks in hashes.values() if len(ks) > 1]
    real = {k for k in state if tm.part_of(k) != "buffer"}
    stored = sum(int(state[k].size) for k in real)
    unique = sum(int(state[ks[0]].size) for ks in hashes.values() if ks[0] in real)
    buf_bytes = sum(int(v.nbytes) for k, v in state.items() if k not in real)
    return {"file": os.path.basename(path), "file_bytes": os.path.getsize(path),
            "dtypes": sorted({str(v.dtype) for v in state.values()}),
            "params_stored": stored, "params_unique": unique, "buffer_bytes_in_file": buf_bytes, "duplicate_tensors": dup,
            "params_by_part": parts, "tensors": tensors,
            "config": {"hidden": cfg.hidden, "layers": cfg.layers, "heads": cfg.heads,
                       "vocab": cfg.vocab, "inner": cfg.inner, "attention": cfg.attention}}


def token_usage(chunks, vocab, ref_lp):
    used = np.unique(chunks)
    mask = np.ones(vocab, bool)
    mask[used] = False
    mass = float(np.mean([np.exp(lp[:, mask].astype(np.float64)).sum(-1).mean() for lp in ref_lp]))
    return {"distinct_tokens_in_eval": int(used.size), "vocab": vocab,
            "ref_prob_mass_on_unseen_tokens": mass}


def stage0(args, cfg, state, chunks, prompts, tok):
    log("stage0: breakdown + reference eval")
    model = tm.GPTNeo(cfg, state)
    t0 = time.time()
    ref = evaluate(model, chunks, prompts, tok=tok, timing=True)
    ref["eval_seconds"] = time.time() - t0
    info = breakdown(cfg, state, tm.stored_file(args.model))
    info["reference"] = {k: v for k, v in ref.items() if k not in ("lp", "gens")}
    info["token_usage"] = token_usage(chunks, cfg.vocab, ref["lp"])
    if args.trim_counts:
        cnt = np.load(args.trim_counts)
        seen = cnt > 0
        mass = float(np.mean([np.exp(lp[:, ~seen].astype(np.float64)).sum(-1).mean() for lp in ref["lp"]]))
        info["token_usage"].update({"training_text_counts": args.trim_counts,
                                    "distinct_tokens_in_training_text": int(seen.sum()),
                                    "ref_prob_mass_outside_training_vocab": mass,
                                    "eval_tokens_outside_training_vocab": int(np.sum(~seen[chunks]))})
    np.save(os.path.join(args.out, "ref_lp.npy"), np.stack(ref["lp"]).astype(np.float16))
    with open(os.path.join(args.out, "ref_gens.json"), "w") as f:
        json.dump(ref["gens"], f)
    dump(args, "stage0.json", info)
    log(f"  ref PPL {ref['ppl']:.3f}; {info['token_usage']}")
    return ref


def load_ref(args):
    lp = np.load(os.path.join(args.out, "ref_lp.npy"))
    with open(os.path.join(args.out, "ref_gens.json")) as f:
        gens = json.load(f)
    return {"lp": lp, "gens": gens}


def buffer_derivable(name, v, cfg):
    """Is this stored buffer exactly what the config would generate?"""
    if name.endswith("masked_bias"):
        return True  # a constant fill value
    i = int(name.split(".h.")[1].split(".")[0])
    n = v.shape[-1]
    m = np.tril(np.ones((n, n), bool))
    if cfg.attention[i] == "local":
        m ^= np.tril(m, -cfg.window)
    return bool(np.array_equal(v.reshape(n, n), m))


def stage_lossless(args, cfg, state, chunks, prompts, tok, ref):
    log("lossless: per-tensor exact coding")
    rows = {}
    tot_bits = {"plain": 0.0, "shuffled": 0.0}
    n_all = 0
    seen = set()
    buffers = {}
    for k, v in state.items():
        if tm.part_of(k) == "buffer":
            buffers[k] = {"bytes": int(v.nbytes), "derivable": buffer_derivable(k, v, cfg)}
            continue
        h = hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
        if h in seen:
            rows[k] = {"duplicate_of_earlier": True, "n": int(v.size)}
            continue
        seen.add(h)
        r = formats.lossless_tensor(v, args.coder)
        r["part"] = tm.part_of(k)
        r["duplicate_rows"] = formats.duplicate_rows(v)
        rows[k] = r
        tot_bits["plain"] += r["coded_plain_bits"] * r["n"]
        tot_bits["shuffled"] += r["coded_shuffled_bits"] * r["n"]
        n_all += r["n"]
    out = {"coder": args.coder if formats.zstandard else "lzma", "tensors": rows, "buffers": buffers,
           "unique_params": n_all,
           "bits_per_param_plain": tot_bits["plain"] / n_all,
           "bits_per_param_shuffled": tot_bits["shuffled"] / n_all}
    log(f"  coded: {out['bits_per_param_shuffled']:.2f} bits/param (shuffled), "
        f"{out['bits_per_param_plain']:.2f} plain")
    log("lossless: exact-rank check + low-rank predictor")
    spec = {}
    pred = {}
    for k in tm.matrix_names(cfg):
        w = state[k]
        if min(w.shape) > 1024 and max(w.shape) > 20000:
            spec[k] = formats.spectrum(w[:: max(1, w.shape[0] // 8192)])  # row sample of wte
            spec[k]["note"] = "row sample"
        else:
            spec[k] = formats.spectrum(w)
        if tm.part_of(k) in ("attn", "mlp") or k.endswith("wte.weight"):
            m = min(w.shape)
            pred[k] = formats.lowrank_predictor_bits(w, [m // 16, m // 4, m // 2], args.coder)
    out["spectrum"] = spec
    out["lowrank_predictor"] = pred
    log("lossless: attention gauge rewrite (exactly equivalent in exact arithmetic)")
    g_state, g = formats.gauge_canonical(state, cfg)
    g_plain = {k: v for k, v in g_state.items() if k != "_gauge_cols"}
    res = evaluate(tm.GPTNeo(cfg, g_plain),
                   chunks, prompts, ref=ref, tok=tok)
    g.update({k: res[k] for k in ("ppl", "kl", "top1_agree", "greedy_identical", "greedy_prefix_frac")})
    g["total_params"] = int(sum(v.size for k, v in state.items() if tm.part_of(k) != "buffer"))
    # compact storage round trip: save without identity columns, reload, compare
    gpath = os.path.join(args.out, "gauge_compact.npz")
    formats.gauge_save(gpath, g_state, cfg)
    back = formats.gauge_load(gpath, cfg)
    g["compact_file_bytes"] = os.path.getsize(gpath)
    g["dense_fp32_bytes"] = int(4 * g["total_params"])
    g["reload_bit_exact"] = all(np.array_equal(back[k], g_plain[k]) for k in back)
    m_mem, m_back = tm.GPTNeo(cfg, g_plain), tm.GPTNeo(cfg, back)
    g["reload_logits_bit_exact"] = bool(all(np.array_equal(m_mem.forward(c), m_back.forward(c)) for c in chunks[:2]))
    z = np.load(gpath)
    direct = {f"transformer.h.{i}.attn.attention.{w}_proj.weight": formats.GaugeHeadOp(z, i, w, cfg)
              for i in range(cfg.layers) for w in ("q", "v")}
    rd = evaluate(tm.GPTNeo(cfg, back, direct), chunks, prompts, ref=ref, tok=tok)
    g["direct_exec"] = {k: rd[k] for k in ("ppl", "kl", "top1_agree", "greedy_identical")}
    os.remove(gpath)
    out["gauge"] = g
    log(f"  gauge: {g['params_not_stored']} params not stored, KL {g['kl']:.2e}, "
        f"greedy {g['greedy_identical']}; compact reload bit-exact {g['reload_bit_exact']}, "
        f"logits {g['reload_logits_bit_exact']}; direct execution KL {g['direct_exec']['kl']:.2e}")
    dump(args, "lossless.json", out)


PARTS = {"blocks": ("attn", "mlp"), "embed": ("embed",), "all": ("attn", "mlp", "embed", "pos")}


def stage_lossy(args, cfg, state, chunks, prompts, tok, ref):
    results = []
    done = set()
    path = os.path.join(args.out, "lossy.jsonl")
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            results.append(r)
            done.add((r["format"], r["parts"]))
    small_bits = 32 * sum(v.size for k, v in state.items() if v.ndim == 1 and tm.part_of(k) == "small")
    keep = None
    if args.trim_counts:
        keep = np.nonzero(np.load(args.trim_counts) >= args.trim_min)[0]
        log(f"vocab trim: keeping {len(keep)} of {cfg.vocab} tokens (seen >= {args.trim_min}x in {args.trim_counts})")
    jobs = [(f, p) for f in args.formats for p in args.parts]
    if keep is not None:
        jobs += [("trim+" + f, p) for f in args.trim_formats for p in ("all",)]
    for fmt, parts in jobs:
        if True:
            if (fmt, parts) in done:
                continue
            if fmt.startswith(("lb", "hyb")) and parts in ("embed", "all") and fmt not in args.lb_embed:
                continue
            log(f"lossy: {fmt} on {parts}")
            t0 = time.time()
            ops = {}
            bits = {"embed": 0, "pos": 0, "attn": 0, "mlp": 0, "small": small_bits}
            base = fmt[5:] if fmt.startswith("trim+") else fmt
            for k in tm.matrix_names(cfg):
                p = tm.part_of(k)
                if fmt.startswith("trim+") and p == "embed":
                    inner = (formats.fp32_op if base in ("fp32", "blocks-fp32") else formats.FORMATS[base])(
                        state[k][keep], fit_steps=args.fit_steps)
                    ops[k] = formats.TrimmedVocab(inner, keep, cfg.vocab)
                    bits[p] += ops[k].bits
                elif p in PARTS[parts] and base != "fp32":
                    ops[k] = formats.FORMATS[base](state[k], fit_steps=args.fit_steps)
                    bits[p] += ops[k].bits
                else:
                    bits[p] += 32 * state[k].size
            conv = time.time() - t0
            res = evaluate(tm.GPTNeo(cfg, state, ops), chunks, prompts, ref=ref, tok=tok,
                           timing=args.timing)
            total = sum(bits.values())
            mats = sum(state[k].size for k in tm.matrix_names(cfg) if tm.part_of(k) in PARTS[parts])
            fmt_bits = sum(bits[p] for p in PARTS[parts])
            row = {"format": fmt, "parts": parts, "convert_seconds": conv,
                   "bits_by_part": {k: int(v) for k, v in bits.items()},
                   "total_bytes": int(total // 8), "bpw_of_compressed_parts": fmt_bits / mats,
                   **{k: v for k, v in res.items() if k not in ("gens", "lp")}}
            if tok is not None:
                row["stories"] = res["stories"][:3]
            results.append(row)
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            log(f"  {total / 8 / 1e6:.1f} MB, ppl {res['ppl']:.3f}, KL {res['kl']:.4f}, "
                f"top1 {res['top1_agree']:.3f}, greedy {res['greedy_identical']} "
                f"({res['greedy_prefix_frac']:.2f}) [{conv:.0f}s convert]")
    return results


def dump(args, name, obj):
    with open(os.path.join(args.out, name), "w") as f:
        json.dump(obj, f, indent=1, default=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["stage0", "lossless", "lossy", "all", "report"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", help="TinyStories validation text (omit for a synthetic run)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunks", type=int, default=32)
    ap.add_argument("--calib-chunks", type=int, default=4)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--prompts", type=int, default=20)
    ap.add_argument("--coder", default="zstd")
    ap.add_argument("--formats", nargs="+", default=list(formats.FORMATS))
    ap.add_argument("--parts", nargs="+", default=["blocks", "embed", "all"])
    ap.add_argument("--lb-embed", nargs="*", default=["lb0.55", "hyb0.55+t"],
                    help="LittleBit formats also run on the embedding (slowest: vocab x hidden)")
    ap.add_argument("--fit-steps", type=int, default=30)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--trim-counts", help="token counts .npy from training text (enables vocab-trim configs)")
    ap.add_argument("--trim-min", type=int, default=1)
    ap.add_argument("--trim-formats", nargs="+", default=["fp32", "int8", "q4_0", "ternary"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.stage == "report":
        import report
        report.write(args.out)
        return
    cfg = tm.load_config(args.model)
    t0 = time.time()
    state = tm.load_state(args.model)
    log(f"loaded {args.model} in {time.time() - t0:.1f}s: "
        f"{sum(v.size for v in state.values()) / 1e6:.2f}M params stored")
    if "lm_head.weight" in state and np.array_equal(state["lm_head.weight"], state["transformer.wte.weight"]):
        log("  lm_head.weight is a stored copy of wte (tied)")
    chunks, prompts, tok = load_tokens(args, cfg)
    if args.stage in ("stage0", "all"):
        stage0(args, cfg, state, chunks, prompts, tok)
    ref = load_ref(args)
    if args.stage in ("lossless", "all"):
        stage_lossless(args, cfg, state, chunks, prompts, tok, ref)
    if args.stage in ("lossy", "all"):
        stage_lossy(args, cfg, state, chunks, prompts, tok, ref)
    if args.stage == "all":
        import report
        report.write(args.out)
    log("done")


if __name__ == "__main__":
    main()
