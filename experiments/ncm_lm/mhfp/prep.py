"""Real-data preparation for MHFP-0 (spec section 2): parquet -> deterministic dedup -> tokenise -> doc-disjoint splits -> memmaps.

Nothing here downloads. It reads parquet files and a SentencePiece model that are already on disk and writes:
  <out>/<split>.tokens.u16   packed tokens, each document followed by EOS
  <out>/<split>.docs.u32     global document index for every token (EOS belongs to its document)
  <out>/manifest.json        inputs (SHA-256), tokenizer facts, quotas, counts, seed

Documents are deduplicated by whitespace-normalised text. If identical text occurs under different source ids,
the canonical row is selected by lexicographically smallest (source id, raw text), independent of parquet order.
The surviving documents are then ordered by SHA-256(salt + source id), and evaluation splits are filled in the
fixed order of SPLITS. This makes token and document-id streams byte-identical under input-row shuffling, provided
the input document set is unchanged. Documents are never cut between splits.

The control pool for A2s (20,000 windows) is its own split, used by no arm for training.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Iterable, Iterator

import numpy as np

SALT = "mhfp0-split-v1"
EOS_ID = 2  # Mistral-7B-v0.1 SentencePiece: unk 0, bos 1, eos 2
VOCAB = 32000

# (name, quota in tokens). probe-test size is our choice (spec gives none): 2M tokens.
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
    return hashlib.sha256((salt + "\\0" + source_id).encode()).digest()


def read_parquet_docs(paths: list[str], id_col: str = "id", text_col: str = "text",
                      batch_rows: int = 4096) -> Iterator[tuple[str, str]]:
    import pyarrow.parquet as pq
    for p in paths:
        f = pq.ParquetFile(p)
        for b in f.iter_batches(batch_size=batch_rows, columns=[id_col, text_col]):
            yield from zip(b.column(0).to_pylist(), b.column(1).to_pylist())


def iter_canonical_docs(paths: list[str], *, max_docs: int | None = None, salt: str = SALT,
                        stats: dict | None = None) -> Iterator[tuple[str, str]]:
    """Yield one deterministic representative per normalised-text duplicate, in split-hash order.

    SQLite keeps the dedup index on disk, avoiding a Python set proportional to the corpus size. A duplicate
    source id may repeat only for the same normalised text. For duplicate text under different ids, the
    lexicographically smallest (id, raw text) pair wins, making selection independent of row order.
    """
    counts = {"docs_read": 0, "duplicates_removed": 0, "empty_removed": 0, "docs_kept": 0}
    with tempfile.TemporaryDirectory(prefix="mhfp-dedup-") as td:
        db = sqlite3.connect(os.path.join(td, "dedup.sqlite"))
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA temp_store=FILE")
        db.execute("CREATE TABLE docs (text_hash BLOB PRIMARY KEY, norm TEXT NOT NULL, source_id TEXT NOT NULL, raw_text TEXT NOT NULL, split_key BLOB NOT NULL)")
        db.execute("CREATE TABLE source_ids (source_id TEXT PRIMARY KEY, text_hash BLOB NOT NULL)")
        for sid0, raw0 in read_parquet_docs(paths):
            if max_docs is not None and counts["docs_read"] >= max_docs:
                break
            counts["docs_read"] += 1
            if raw0 is None or not str(raw0).strip():
                counts["empty_removed"] += 1
                continue
            if sid0 is None:
                raise ValueError("source id must not be null")
            sid, raw = str(sid0), str(raw0)
            norm = " ".join(raw.split())
            digest = hashlib.sha1(norm.encode()).digest()
            prior = db.execute("SELECT text_hash FROM source_ids WHERE source_id=?", (sid,)).fetchone()
            if prior is not None and prior[0] != digest:
                raise ValueError(f"duplicate source id with different text: {sid!r}")
            if prior is None:
                db.execute("INSERT INTO source_ids VALUES (?, ?)", (sid, digest))
            old = db.execute("SELECT norm, source_id, raw_text FROM docs WHERE text_hash=?", (digest,)).fetchone()
            if old is None:
                db.execute("INSERT INTO docs VALUES (?, ?, ?, ?, ?)",
                           (digest, norm, sid, raw, split_key(sid, salt)))
            else:
                if old[0] != norm:
                    raise ValueError("SHA-1 collision between different normalised documents")
                counts["duplicates_removed"] += 1
                if (sid, raw) < (old[1], old[2]):
                    db.execute("UPDATE docs SET source_id=?, raw_text=?, split_key=? WHERE text_hash=?",
                               (sid, raw, split_key(sid, salt), digest))
        db.commit()
        counts["docs_kept"] = db.execute("SELECT COUNT(*) FROM docs").fetchone()[0]
        if stats is not None:
            stats.update(counts)
        cursor = db.execute("SELECT source_id, raw_text FROM docs ORDER BY split_key, text_hash")
        for sid, raw in cursor:
            yield sid, raw
        db.close()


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


def prepare(parquet_paths: list[str], tokenizer_path: str, out_dir: str, *, splits=SPLITS, expect_vocab: int = VOCAB,
            eos_id: int = EOS_ID, max_docs: int | None = None, workers: int = 1, text_batch: int = 512) -> dict:
    """Build split files in deterministic document-hash order, using disk-backed dedup metadata."""
    tok = tokenizer_facts(tokenizer_path)
    if tok["vocab"] != expect_vocab or tok["eos_id"] != eos_id:
        raise ValueError(f"tokenizer mismatch: {tok}")
    os.makedirs(out_dir, exist_ok=True)

    names = [name for name, _ in splits] + ["train"]
    handles, paths = {}, {}
    counts = {name: {"docs": 0, "tokens": 0} for name in names}
    for name in names:
        tpath = os.path.join(out_dir, f"{name}.tokens.u16")
        dpath = os.path.join(out_dir, f"{name}.docs.u32")
        paths[name] = (tpath, dpath)
        handles[name] = (open(tpath, "wb"), open(dpath, "wb"))

    source_stats = {}
    docs = iter_canonical_docs(parquet_paths, max_docs=max_docs, stats=source_stats)
    batches = _batched(docs, text_batch)
    enc = _Encoder(tokenizer_path)
    pool = None
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(workers)

    def encoded_batches():
        if pool is None:
            for b in batches:
                yield b, enc([raw for _, raw in b])
            return
        pending = []
        for b in batches:
            pending.append((b, pool.apply_async(enc, ([raw for _, raw in b],))))
            if len(pending) >= 2 * workers:
                b0, r0 = pending.pop(0)
                yield b0, r0.get()
        for b0, r0 in pending:
            yield b0, r0.get()

    filled = {name: 0 for name, _ in splits}
    si = 0
    doc_index = 0
    try:
        for batch, token_batch in encoded_batches():
            for (sid, _), token_ids in zip(batch, token_batch):
                while si < len(splits) and filled[splits[si][0]] >= splits[si][1]:
                    si += 1
                name = splits[si][0] if si < len(splits) else "train"
                arr = np.asarray([*token_ids, eos_id], dtype=np.int64)
                if arr.max() >= expect_vocab or arr.min() < 0:
                    raise ValueError(f"token id out of range in {sid!r}")
                if (arr[:-1] == eos_id).any():
                    raise ValueError(f"EOS inside document {sid!r}")
                tf, df = handles[name]
                arr.astype(np.uint16).tofile(tf)
                np.full(len(arr), doc_index, dtype=np.uint32).tofile(df)
                counts[name]["docs"] += 1
                counts[name]["tokens"] += len(arr)
                if name != "train":
                    filled[name] += len(arr)
                doc_index += 1
    finally:
        if pool is not None:
            pool.close()
            pool.join()
        for pair in handles.values():
            pair[0].close()
            pair[1].close()

    # Empty splits still get a one-element backing file so load_split can create a memmap of shape (1,) and slice to 0.
    for name in names:
        tpath, dpath = paths[name]
        if os.path.getsize(tpath) == 0:
            np.zeros(1, dtype=np.uint16).tofile(tpath)
            np.zeros(1, dtype=np.uint32).tofile(dpath)
        counts[name]["windows"] = counts[name]["tokens"] // CTX
        counts[name]["sha256_tokens.u16"] = sha256_file(tpath)
        counts[name]["sha256_docs.u32"] = sha256_file(dpath)

    manifest = {
        "version": 2, "salt": SALT, "ctx": CTX,
        "inputs": [{"path": os.path.basename(p), "sha256": sha256_file(p), "bytes": os.path.getsize(p)}
                   for p in parquet_paths],
        "tokenizer": tok, "quotas": [list(q) for q in splits],
        **source_stats, "max_docs": max_docs, "splits": counts,
        "deduplication": "whitespace-normalised SHA-1; canonical representative is lexicographically smallest (source_id, raw_text)",
        "document_order": "SHA-256(salt + source_id), then text hash",
        "limitations": ["near-duplicates not detected", "probe_test quota (2M tokens) chosen in P0, not in spec v1.1"],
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
