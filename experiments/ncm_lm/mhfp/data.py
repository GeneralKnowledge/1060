"""Token stream, document ids, fixed window order, and A2s partner selection (spec sections 2 and 4)."""
from __future__ import annotations

import hashlib

import numpy as np
import torch


def dedup_documents(docs: list[str]) -> tuple[list[str], int]:
    """Drop exact duplicates by SHA-1 of whitespace-normalised text. Returns (kept, n_removed)."""
    seen, kept = set(), []
    for d in docs:
        key = hashlib.sha1(" ".join(d.split()).encode()).digest()
        if key not in seen:
            seen.add(key)
            kept.append(d)
    return kept, len(docs) - len(kept)


def pack(doc_tokens: list[list[int]], eos: int) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate documents, each followed by EOS. Returns (tokens uint16/uint32, doc ids uint32).
    The EOS belongs to the document it ends."""
    toks, ids = [], []
    for i, d in enumerate(doc_tokens):
        toks.extend(d)
        toks.append(eos)
        ids.extend([i] * (len(d) + 1))
    dt = np.uint16 if max(toks, default=0) < 65536 else np.uint32
    return np.asarray(toks, dtype=dt), np.asarray(ids, dtype=np.uint32)


class WindowStream:
    """Non-overlapping ctx-token windows in one fixed shuffled order (identical for every arm).

    The cursor (number of windows consumed) is the only state; it is saved in checkpoints. Passing the
    end starts a new epoch in the same order (used only by A0-rep)."""

    def __init__(self, tokens: np.ndarray, doc_ids: np.ndarray, ctx: int, order_seed: int = 1234):
        n = len(tokens) // ctx
        if n == 0:
            raise ValueError("corpus shorter than one window")
        self.tokens, self.doc_ids, self.ctx = tokens, doc_ids, ctx
        self.order = np.random.default_rng(order_seed).permutation(n)
        self.cursor = 0
        self.limit = n  # A0-rep: set to X's window count so later windows repeat the same order

    def __len__(self):
        return len(self.order)

    def window(self, k: int):
        w = int(self.order[k % self.limit])
        s = slice(w * self.ctx, (w + 1) * self.ctx)
        return self.tokens[s].astype(np.int64), self.doc_ids[s].astype(np.int64)

    def next_batch(self, n: int):
        xs, ds = zip(*(self.window(self.cursor + i) for i in range(n)))
        self.cursor += n
        return torch.from_numpy(np.stack(xs)), torch.from_numpy(np.stack(ds))


def choose_partners(doc: torch.Tensor, pool_doc: torch.Tensor | None, rng: np.random.Generator,
                    max_draws: int = 50):
    """A2s partner map. Returns (idx, n_pool) where idx[b] indexes [batch rows; pool rows].

    Guarantee: the set of document ids of the partner window is disjoint from that of window b.
    First tries up to max_draws random derangements of the batch, keeping the one with the fewest
    conflicts; any row still in conflict takes the next document-disjoint pool window (pool rows are
    scanned in a fixed order starting at a random offset). Raises if a row cannot be served."""
    B = doc.shape[0]
    sets = [set(doc[b].tolist()) for b in range(B)]
    best, best_bad = None, None
    for _ in range(max_draws):
        perm = rng.permutation(B)
        if B > 1 and np.any(perm == np.arange(B)):
            continue
        bad = [b for b in range(B) if sets[b] & sets[perm[b]]] if B > 1 else [0]
        if best is None or len(bad) < len(best_bad):
            best, best_bad = perm, bad
        if not bad:
            break
    if best is None:
        best, best_bad = np.arange(B), list(range(B))
    idx = best.astype(np.int64).copy()
    n_pool = 0
    if best_bad:
        if pool_doc is None or len(pool_doc) == 0:
            raise RuntimeError("A2s: no document-disjoint partner and no control pool")
        psets = [set(pool_doc[i].tolist()) for i in range(len(pool_doc))]
        start = int(rng.integers(len(psets)))
        for b in best_bad:
            for k in range(len(psets)):
                i = (start + k) % len(psets)
                if not (sets[b] & psets[i]):
                    idx[b] = B + i
                    n_pool += 1
                    break
            else:
                raise RuntimeError("A2s: control pool has no document-disjoint window")
    return torch.from_numpy(idx), n_pool


def synthetic_corpus(n_docs: int, vocab: int, eos: int, seed: int = 0, min_len: int = 5, max_len: int = 400):
    """Random documents for CPU tests only (no downloads)."""
    rng = np.random.default_rng(seed)
    docs = [rng.integers(2, vocab, size=int(rng.integers(min_len, max_len))).tolist() for _ in range(n_docs)]
    return pack(docs, eos)
