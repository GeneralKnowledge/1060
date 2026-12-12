"""Real-data preparation for MHFP-0 (spec section 2): parquet -> dedup -> tokenise -> doc-disjoint splits -> memmaps.

Nothing here downloads. It reads parquet files and a SentencePiece model that are already on disk (on Kaggle, after
the approved download step) and writes one directory:

  <out>/<split>.tokens.u16   packed tokens, each document followed by EOS
  <out>/<split>.docs.u32     global document index for every token (EOS belongs to the document it ends)
  <out>/manifest.json        inputs (SHA-256), tokenizer facts, quotas, counts, seed

Split rule. Documents are ordered by SHA-256(salt + source id), which depends only on the id, never on file or row
order. Walking that order, the evaluation splits are filled first, each until its token quota is reached, in the
fixed order of SPLITS; every remaining document goes to train. A document is never cut between splits, so the splits
are disjoint by construction, and a document's split does not change if other documents are added or removed before it
in file order (only quota boundaries can move).

Dedup. Exact duplicates by SHA-1 of whitespace-normalised text (data.dedup_documents), first occurrence in file order
kept. Near-duplicates are not detected (stated limitation).

The control pool for A2s (20,000 windows) is its own split, used by no arm for training.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterable, Iterator

import numpy as np

SALT = "mhfp0-split-v1"
EOS_ID = 2  # Mistral-7B-v0.1 SentencePiece: unk 0, bos 1, eos 2
VOCAB = 32000

# (name, quota in tokens). Window quotas are windows x ctx. probe-test size is our choice (spec gives none): 2M tokens.
CTX = 1024
SPLITS: tuple[tuple[str, int], ...] = (
    ("val", 5_000_000),
    ("probe_train", 10_000_000),
    ("probe_test", 2_000_000),
    ("accept_eval", 2_000 * CTX),
    ("pool", 20_000 * CTX),
)


def sha256_file(path: str, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def split_key(source_id: str, salt: str = SALT) -> bytes:
    return hashlib.sha256((salt + "\0" + source_id).encode()).digest()


def read_parquet_docs(paths: list[str], id_col: str = "id", text_col: str = "text",
                      batch_rows: int = 4096) -> Iterator[tuple[str, str]]:
    import pyarrow.parquet as pq
    for p in paths:
        f = pq.ParquetFile(p)
        for b in f.iter_batches(batch_size=batch_rows, columns=[id_col, text_col]):
            yield from zip(b.column(0).to_pylist(), b.column(1).to_pylist())


class _Encoder:
    """Picklable wrapper so a multiprocessing pool can load the model once per worker."""

    def __init__(self, model_path: str):
        self.model_path = model_path
        self.sp = None

    def __call__(self, texts: list[str]) -> list[list[int]]:
        if self.sp is None:
            import sentencepiece as spm
            self.sp = spm.SentencePieceProcessor(model_file=self.model_path)
        return self.sp.encode(texts, out_type=int)


def tokenizer_facts(model_path: str) -> dict:
    import sentencepiece as spm
    sp = spm.SentencePieceProcessor(model_file=model_path)
    return {"path": os.path.basename(model_path), "sha256": sha256_file(model_path), "vocab": sp.get_piece_size(),
            "eos_id": sp.eos_id(), "bos_id": sp.bos_id(), "unk_id": sp.unk_id(), "add_bos": False}


def _batched(it: Iterable, n: int) -> Iterator[list]:
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


def peak_rss_mib() -> float:
    """Peak resident memory of this process (and finished children, e.g. tokeniser workers), MiB."""
    import resource
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round(max(own, kids) / 1024, 1)  # Linux reports KiB


def _norm_hash(text: str) -> bytes:
    return hashlib.sha1(" ".join(text.split()).encode()).digest()


def _canon_key(sid: str, text: str, salt: str = SALT) -> tuple[bytes, bytes]:
    return split_key(sid, salt), hashlib.sha256(text.encode()).digest()


def canonical_documents(parquet_paths: list[str], max_docs: int | None = None, salt: str = SALT):
    """Pass over the sources: for each normalised text keep the copy with the smallest (split key, raw-text hash).

    Returns ({norm hash: (split key, raw hash)}, counts). Raises if one source id carries two different texts."""
    canon: dict[bytes, tuple[bytes, bytes]] = {}
    id_text: dict[str, bytes] = {}
    n_read = n_empty = 0
    for sid, text in read_parquet_docs(parquet_paths):
        if max_docs is not None and n_read >= max_docs:
            break
        n_read += 1
        if not text or not text.strip():
            n_empty += 1
            continue
        h = _norm_hash(text)
        if id_text.setdefault(sid, h) != h:
            raise ValueError(f"duplicate source id with different text: {sid!r}")
        k = _canon_key(sid, text, salt)
        if h not in canon or k < canon[h]:
            canon[h] = k
    n_dup = n_read - n_empty - len(canon)
    return canon, {"docs_read": n_read, "duplicates_removed": n_dup, "empty_removed": n_empty}


def iter_canonical(parquet_paths: list[str], canon: dict, max_docs: int | None = None, salt: str = SALT):
    """Yield (source id, text) for each canonical document once, in file order."""
    done: set[bytes] = set()
    n = 0
    for sid, text in read_parquet_docs(parquet_paths):
        if max_docs is not None and n >= max_docs:
            return
        n += 1
        if not text or not text.strip():
            continue
        h = _norm_hash(text)
        if h in done or canon[h] != _canon_key(sid, text, salt):
            continue
        done.add(h)
        yield sid, text


def prepare(parquet_paths: list[str], tokenizer_path: str, out_dir: str, *, splits=SPLITS, expect_vocab: int = VOCAB,
            eos_id: int = EOS_ID, max_docs: int | None = None, workers: int = 1, text_batch: int = 512) -> dict:
    """Build the split memmaps and manifest. Returns the manifest."""
    tok = tokenizer_facts(tokenizer_path)
    if tok["vocab"] != expect_vocab or tok["eos_id"] != eos_id:
        raise ValueError(f"tokenizer mismatch: {tok}")
    os.makedirs(out_dir, exist_ok=True)
    tmp_tok = os.path.join(out_dir, "_all.tokens.u16")

    # pass 0: pick one canonical document per normalised text, independent of row order
    t0 = time.monotonic()
    canon, stats = canonical_documents(parquet_paths, max_docs)
    keys, offs, lens = [], [], []

    def docs():
        yield from iter_canonical(parquet_paths, canon, max_docs)

    # pass 1: tokenise the canonical documents (file order) into one temporary stream
    enc = _Encoder(tokenizer_path)
    pos = 0
    with open(tmp_tok, "wb") as f:
        batches = _batched(docs(), text_batch)
        if workers > 1:
            import multiprocessing as mp
            pool = mp.get_context("spawn").Pool(workers)

            def gen():  # bounded look-ahead; results consumed in submission order, so output is order-stable
                pending = []
                for b in batches:
                    pending.append((b, pool.apply_async(enc, ([t for _, t in b],))))
                    if len(pending) >= 2 * workers:
                        b0, r0 = pending.pop(0)
                        yield b0, r0.get()
                for b0, r0 in pending:
                    yield b0, r0.get()
            stream = gen()
        else:
            stream = ((b, enc([t for _, t in b])) for b in batches)
        for b, toks in stream:
            for (sid, _), t in zip(b, toks):
                t = list(t) + [eos_id]
                arr = np.asarray(t, dtype=np.int64)
                if arr.max() >= expect_vocab or arr.min() < 0:
                    raise ValueError(f"token id out of range in {sid!r}")
                if (arr[:-1] == eos_id).any():
                    raise ValueError(f"EOS inside document {sid!r}")
                f.write(arr.astype(np.uint16).tobytes())
                keys.append(split_key(sid))
                offs.append(pos)
                lens.append(len(t))
                pos += len(t)
        if workers > 1:
            pool.close()
            pool.join()
    all_tok = np.memmap(tmp_tok, dtype=np.uint16, mode="r", shape=(pos,)) if pos else np.zeros(0, np.uint16)

    # pass 2: assign splits in hash order, then write each split in hash order. The document index stored in
    # docs.u32 is the rank in hash order, so every output byte is independent of parquet row order.
    order = sorted(range(len(keys)), key=keys.__getitem__)
    rank = np.empty(len(order), dtype=np.int64)
    rank[np.asarray(order, dtype=np.int64)] = np.arange(len(order))
    assign: dict[str, list[int]] = {name: [] for name, _ in splits}
    assign["train"] = []
    filled = {name: 0 for name, _ in splits}
    si = 0
    for d in order:
        while si < len(splits) and filled[splits[si][0]] >= splits[si][1]:
            si += 1
        name = splits[si][0] if si < len(splits) else "train"
        assign[name].append(d)
        if name != "train":
            filled[name] += lens[d]
    counts = {}
    for name, docs_ in assign.items():
        n_tok = sum(lens[d] for d in docs_)
        tpath, dpath = (os.path.join(out_dir, f"{name}.{s}") for s in ("tokens.u16", "docs.u32"))
        t_mm = np.memmap(tpath, dtype=np.uint16, mode="w+", shape=(max(n_tok, 1),))
        d_mm = np.memmap(dpath, dtype=np.uint32, mode="w+", shape=(max(n_tok, 1),))
        p = 0
        for d in docs_:
            t_mm[p: p + lens[d]] = all_tok[offs[d]: offs[d] + lens[d]]
            d_mm[p: p + lens[d]] = rank[d]  # unique across splits
            p += lens[d]
        t_mm.flush()
        d_mm.flush()
        del t_mm, d_mm
        counts[name] = {"docs": len(docs_), "tokens": n_tok, "windows": n_tok // CTX,
                        "sha256_tokens.u16": sha256_file(tpath), "sha256_docs.u32": sha256_file(dpath)}
    del all_tok
    os.remove(tmp_tok)

    manifest = {
        "version": 1, "salt": SALT, "ctx": CTX,
        "inputs": [{"path": os.path.basename(p), "sha256": sha256_file(p), "bytes": os.path.getsize(p)}
                   for p in parquet_paths],
        "tokenizer": tok, "quotas": [list(q) for q in splits],  # ordered: the fill order matters
        **stats, "docs_kept": len(keys), "max_docs": max_docs, "splits": counts,
        "resources": {"peak_rss_mib": peak_rss_mib(), "wall_s": round(time.monotonic() - t0, 1)},
        "dedup_rule": "exact match of whitespace-normalised text; canonical copy = min (SHA-256(salt+id), "
                      "SHA-256(raw text)), so the kept copy does not depend on row order",
        "limitations": ["near-duplicates not detected", "probe_test quota (2M tokens) chosen in P0, not in spec v1.1",
                        "max_docs takes the first rows in file order, so a capped run depends on row order"],
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)
    return manifest


def load_split(out_dir: str, name: str) -> tuple[np.ndarray, np.ndarray]:
    with open(os.path.join(out_dir, "manifest.json")) as f:
        n = json.load(f)["splits"][name]["tokens"]
    t = np.memmap(os.path.join(out_dir, f"{name}.tokens.u16"), dtype=np.uint16, mode="r", shape=(max(n, 1),))[:n]
    d = np.memmap(os.path.join(out_dir, f"{name}.docs.u32"), dtype=np.uint32, mode="r", shape=(max(n, 1),))[:n]
    return t, d


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir")
    ap.add_argument("--parquet", nargs="+", required=True)
    ap.add_argument("--tokenizer", required=True, help="SentencePiece tokenizer.model (Mistral-7B-v0.1)")
    ap.add_argument("--max-docs", type=int)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    a = ap.parse_args(argv)
    m = prepare(a.parquet, a.tokenizer, a.out_dir, max_docs=a.max_docs, workers=a.workers)
    print(json.dumps(m["splits"], indent=1))


if __name__ == "__main__":
    main()
