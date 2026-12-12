"""Pre-flight checks on a prepared data directory (no training). Every check is PASS / FAIL with a detail string.

  python -m mhfp.validate <prepared_dir> [--parquet a.parquet ...] [--tokenizer tokenizer.model] [--json out.json]

With --parquet and --tokenizer it also re-reads the sources: it rebuilds the dedup'd document order, re-tokenises a
sample of documents, and recomputes the whole split assignment, so the splits are shown to be reproducible from the
inputs alone.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

from .config import ModelConfig, TrainConfig, aux_for_arm
from .data import WindowStream, choose_partners
from .flops import train_flops_per_token
from .prep import CTX, EOS_ID, VOCAB, _Encoder, canonical_documents, iter_canonical, load_split, sha256_file, split_key


class Report:
    def __init__(self):
        self.checks: list[dict] = []
        self.stats: dict = {}

    def check(self, name: str, ok: bool, detail: str = "", kind: str = "structural"):
        """kind 'structural': the pipeline is wrong if this fails. kind 'capacity': the data is valid but not enough
        for the full experiment (e.g. one shard below the train quota); reported separately, never mixed in."""
        self.checks.append({"check": name, "ok": bool(ok), "detail": detail, "kind": kind})

    def _ok(self, kind):
        return all(c["ok"] for c in self.checks if c["kind"] == kind)

    @property
    def ok(self) -> bool:  # structural validity only
        return self._ok("structural")

    @property
    def capacity_ok(self) -> bool:
        return self._ok("capacity")

    def text(self) -> str:
        lines = []
        for kind in ("structural", "capacity"):
            cs = [c for c in self.checks if c["kind"] == kind]
            lines.append(f"== {kind} ==")
            lines += [f"{'PASS' if c['ok'] else 'FAIL'}  {c['check']}" + (f"  ({c['detail']})" if c["detail"] else "")
                      for c in cs]
            lines.append(f"{kind.upper()} {'PASS' if self._ok(kind) else 'FAIL'}: {sum(c['ok'] for c in cs)}/{len(cs)}")
        return "\n".join(lines)


def _runs(doc: np.ndarray):
    """Start indices and ids of contiguous runs of equal document ids."""
    if len(doc) == 0:
        return np.zeros(0, np.int64), np.zeros(0, doc.dtype)
    starts = np.flatnonzero(np.r_[True, doc[1:] != doc[:-1]])
    return starts, doc[starts]


def validate(out_dir: str, parquet_paths: list[str] | None = None, tokenizer_path: str | None = None,
             expect_vocab: int = VOCAB, eos_id: int = EOS_ID, sample_docs: int = 200, a2s_batches: int = 200,
             micro_batch: int = 16, seed: int = 0) -> Report:
    r = Report()
    with open(os.path.join(out_dir, "manifest.json")) as f:
        man = json.load(f)
    r.stats["manifest"] = {k: man.get(k) for k in ("docs_read", "duplicates_removed", "empty_removed", "docs_kept",
                                                     "resources")}
    tok = man["tokenizer"]
    r.check("tokenizer vocab and EOS", tok["vocab"] == expect_vocab and tok["eos_id"] == eos_id,
            f"vocab {tok['vocab']}, eos {tok['eos_id']}, bos {tok['bos_id']} not added")
    r.check("window length", man["ctx"] == CTX, f"ctx {man['ctx']}")

    names = list(man["splits"])
    data, id_sets, lens_by_doc = {}, {}, {}
    for name in names:
        t, d = load_split(out_dir, name)
        data[name] = (t, d)
        info = man["splits"][name]
        for suf in ("tokens.u16", "docs.u32"):
            exp = info.get(f"sha256_{suf}")
            if exp:
                got = sha256_file(os.path.join(out_dir, f"{name}.{suf}"))
                r.check(f"{name}: {suf} matches manifest hash", got == exp)
        r.check(f"{name}: token count matches manifest", len(t) == info["tokens"], f"{len(t)} tokens")
        if len(t) == 0:
            id_sets[name] = set()
            continue
        r.check(f"{name}: token ids < vocab", int(t.max()) < expect_vocab, f"max {int(t.max())}")
        starts, ids = _runs(d)
        ends = np.r_[starts[1:], len(d)] - 1
        uniq = np.unique(ids)
        r.check(f"{name}: each document is one contiguous run", len(uniq) == len(ids),
                f"{len(ids)} runs, {len(uniq)} ids")
        r.check(f"{name}: every document ends with EOS", bool((t[ends] == eos_id).all()))
        n_eos = int((t == eos_id).sum())
        r.check(f"{name}: no EOS inside a document", n_eos == len(ids), f"{n_eos} EOS for {len(ids)} docs")
        r.check(f"{name}: doc count matches manifest", len(ids) == info["docs"])
        id_sets[name] = set(uniq.tolist())
        for s, e, i in zip(starts, ends, ids):
            lens_by_doc[int(i)] = int(e - s + 1)

    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    bad = [(a, b, len(id_sets[a] & id_sets[b])) for a, b in pairs if id_sets[a] & id_sets[b]]
    r.check("splits are document-disjoint", not bad, "; ".join(f"{a}/{b}: {n}" for a, b, n in bad))
    for name, quota in man["quotas"]:
        got = man["splits"][name]["tokens"]
        r.check(f"{name}: quota reached", got >= quota, f"{got:,} of {quota:,} tokens", kind="capacity")

    # training budget: equal-FLOP arms must not repeat data (A0 consumes the most tokens)
    m, tc = ModelConfig(), TrainConfig()
    need = {arm: int(tc.flop_budget // train_flops_per_token(m, aux_for_arm(arm))["total"]) for arm in ("A0", "A2", "A3")}
    have = man["splits"].get("train", {}).get("tokens", 0)
    r.stats["train_tokens_needed"] = need
    r.check("train split covers one epoch for every equal-FLOP arm", have >= need["A0"],
            f"{have:,} train tokens; A0 needs {need['A0']:,}", kind="capacity")

    # window statistics on the fixed training order
    if "train" in data and len(data["train"][0]) >= CTX:
        t, d = data["train"]
        stream = WindowStream(np.asarray(t), np.asarray(d), CTX, order_seed=tc.data_order_seed)
        k = min(len(stream), 2000)
        docs_per_win, valid16, bow_ok = [], [], []
        for i in range(k):
            _, dw = stream.window(i)
            docs_per_win.append(len(np.unique(dw)))
            same = [np.r_[dw[j:] == dw[:-j], np.zeros(j, bool)] for j in range(1, 17)]
            valid16.append(same[15].mean())
            bow_ok.append((np.sum(same, axis=0) >= 8).mean())
        r.stats["train_windows"] = len(stream)
        r.stats["docs_per_window_mean"] = float(np.mean(docs_per_win))
        r.stats["windows_with_boundary"] = float(np.mean(np.asarray(docs_per_win) > 1))
        r.stats["valid_t16_fraction"] = float(np.mean(valid16))
        r.stats["bow_eligible_fraction"] = float(np.mean(bow_ok))
        doc_lens = np.fromiter(lens_by_doc.values(), dtype=np.int64)
        r.stats["doc_tokens_p10_p50_p90"] = [int(x) for x in np.percentile(doc_lens, [10, 50, 90])]
        r.check("bag-of-words loss has eligible positions", r.stats["bow_eligible_fraction"] > 0.5,
                f"{r.stats['bow_eligible_fraction']:.3f} of positions")

        # A2s partner selection on real windows, same micro-batch size as training
        if "pool" in data and len(data["pool"][0]) >= CTX:
            pt, pd_ = data["pool"]
            ps = WindowStream(np.asarray(pt), np.asarray(pd_), CTX, order_seed=4321)
            _, pool_doc = ps.next_batch(len(ps))
            rng = np.random.default_rng(seed)
            stream.cursor, used, rows, overlap = 0, 0, 0, 0
            nb = min(a2s_batches, len(stream) // micro_batch)
            for _ in range(nb):
                _, doc = stream.next_batch(micro_batch)
                idx, n_pool = choose_partners(doc, pool_doc, rng)
                all_doc = torch.cat([doc, pool_doc])
                for b in range(micro_batch):
                    overlap += len(set(doc[b].tolist()) & set(all_doc[idx[b]].tolist()))
                used += n_pool
                rows += micro_batch
            r.stats["a2s_pool_fraction"] = used / max(1, rows)
            r.check("A2s (sampled): zero target positions share a document with their source", overlap == 0 and nb > 0,
                    f"first {nb} of {len(stream) // micro_batch} training micro-batches, not every window; "
                    f"pool used for {used}/{rows} rows")
            r.check("A2s: pool and train are document-disjoint", not (id_sets["pool"] & id_sets["train"]))

    if parquet_paths and tokenizer_path:
        _check_sources(r, man, data, lens_by_doc, parquet_paths, tokenizer_path, sample_docs, eos_id, seed)
    return r


def _check_sources(r, man, data, lens_by_doc, parquet_paths, tokenizer_path, sample_docs, eos_id, seed):
    """Rebuild the dedup'd order from the parquet files, then re-tokenise a sample and redo the split assignment."""
    got_hashes = [sha256_file(p) for p in parquet_paths]
    r.check("parquet inputs match manifest", got_hashes == [i["sha256"] for i in man["inputs"]])
    r.check("tokenizer file matches manifest", sha256_file(tokenizer_path) == man["tokenizer"]["sha256"])
    canon, counts = canonical_documents(parquet_paths, man.get("max_docs"), man["salt"])
    r.check("dedup counts reproduce", all(counts[k] == man[k] for k in counts), str(counts))
    kept_ids = [sid for sid, _ in iter_canonical(parquet_paths, canon, man.get("max_docs"), man["salt"])]
    order = sorted(range(len(kept_ids)), key=lambda i: split_key(kept_ids[i], man["salt"]))
    kept = [kept_ids[i] for i in order]  # position = document index stored in docs.u32 (rank in hash order)
    r.check("dedup reproduces document count", len(kept) == man["docs_kept"], f"{len(kept)} kept")
    # where each global doc index lives
    loc = {}
    for name, (_, d) in data.items():
        starts, ids = _runs(np.asarray(d))
        for s, i in zip(starts, ids):
            loc[int(i)] = (name, int(s))
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(kept), size=min(sample_docs, len(kept)), replace=False)
    enc = _Encoder(tokenizer_path)
    want = {kept[int(i)]: int(i) for i in pick}
    texts = {want[sid]: text for sid, text in iter_canonical(parquet_paths, canon, man.get("max_docs"), man["salt"])
             if sid in want}
    toks = enc([texts[int(i)] for i in pick])
    mism = 0
    for i, tk in zip(pick, toks):
        name, s = loc[int(i)]
        stored = np.asarray(data[name][0][s: s + lens_by_doc[int(i)]], dtype=np.int64)
        mism += not np.array_equal(stored, np.asarray([*tk, eos_id]))
    r.check("re-tokenised sample equals stored tokens", mism == 0, f"{len(pick) - mism}/{len(pick)} documents")
    # recompute the assignment walk
    quotas = [tuple(q) for q in man["quotas"]]
    filled, si, wrong = {q: 0 for q, _ in quotas}, 0, 0
    for d in range(len(kept)):  # kept is already in hash order
        while si < len(quotas) and filled[quotas[si][0]] >= quotas[si][1]:
            si += 1
        name = quotas[si][0] if si < len(quotas) else "train"
        if name != "train":
            filled[name] += lens_by_doc[d]
        wrong += loc[d][0] != name
    r.check("split assignment reproduces from source ids", wrong == 0, f"{wrong} documents differ")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prepared_dir")
    ap.add_argument("--parquet", nargs="*")
    ap.add_argument("--tokenizer")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    r = validate(a.prepared_dir, a.parquet, a.tokenizer)
    print(r.text())
    if r.ok and not r.capacity_ok:
        print("Pipeline structurally valid; the data is not enough for the full experiment (capacity checks).")
    print(json.dumps(r.stats, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"ok": r.ok, "capacity_ok": r.capacity_ok, "checks": r.checks, "stats": r.stats}, f, indent=1)
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
