"""Offline tests for the real-data pipeline: a tiny SentencePiece model and a synthetic parquet, both made in the test.
No downloads. The real Mistral tokenizer and FineWeb-Edu shards are only touched in the approved smoke session."""
from __future__ import annotations

import io
import json
import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
spm = pytest.importorskip("sentencepiece")

from mhfp.prep import load_split, prepare
from mhfp.validate import validate

V = 300
SPLITS = (("val", 20_000), ("probe_train", 20_000), ("probe_test", 10_000), ("accept_eval", 4 * 1024),
          ("pool", 40 * 1024))
BUDGET_CHECK = "train split covers one epoch for every equal-FLOP arm"  # cannot pass on a toy corpus


def _words(rng, n):
    syl = ["ka", "lo", "mi", "ne", "ru", "ta", "vo", "si", "pe", "du", "ra", "go"]
    return " ".join("".join(rng.choice(syl, size=rng.integers(1, 4))) for _ in range(n))


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    d = tmp_path_factory.mktemp("corpus")
    rng = np.random.default_rng(0)
    texts = [_words(rng, int(rng.integers(30, 250))) + "." for _ in range(1500)]
    model = io.BytesIO()
    spm.SentencePieceTrainer.train(sentence_iterator=iter(texts[:400]), model_writer=model, vocab_size=V,
                                   model_type="bpe", unk_id=0, bos_id=1, eos_id=2, pad_id=-1,
                                   minloglevel=2)
    tok = d / "tokenizer.model"
    tok.write_bytes(model.getvalue())
    ids = [f"<urn:uuid:{i:08d}>" for i in range(len(texts))]
    clean = d / "clean.parquet"
    pq.write_table(pa.table({"id": ids, "text": texts}), clean, row_group_size=200)
    # duplicates: one exact copy, one whitespace variant, plus empty and blank documents
    dup_ids = ids + ["<dup-1>", "<dup-2>", "<empty>", "<blank>"]
    dup_texts = texts + [texts[3], "  " + texts[5].replace(" ", "\n  "), "", "   \n"]
    dups = d / "dups.parquet"
    pq.write_table(pa.table({"id": dup_ids, "text": dup_texts}), dups)
    perm = np.random.default_rng(1).permutation(len(texts))
    shuffled = d / "shuffled.parquet"
    pq.write_table(pa.table({"id": [ids[i] for i in perm], "text": [texts[i] for i in perm]}), shuffled)
    # the review's case: the same text under several source ids (exact copies and whitespace variants), plus an
    # identical row repeated, written in two row orders
    many_ids, many_texts = list(ids), list(texts)
    for k in range(40):
        src = int(rng.integers(len(texts)))
        variant = texts[src] if k % 2 else texts[src].replace(" ", "  ", 3)
        many_ids.append(f"<copy-{k}>")
        many_texts.append(variant)
    many_ids.append(ids[7])
    many_texts.append(texts[7])
    perm2 = np.random.default_rng(2).permutation(len(many_ids))
    dup_a, dup_b = d / "dupids_a.parquet", d / "dupids_b.parquet"
    pq.write_table(pa.table({"id": many_ids, "text": many_texts}), dup_a, row_group_size=300)
    pq.write_table(pa.table({"id": [many_ids[i] for i in perm2], "text": [many_texts[i] for i in perm2]}), dup_b,
                   row_group_size=300)
    return {"dir": d, "tok": str(tok), "clean": str(clean), "dups": str(dups), "shuffled": str(shuffled),
            "dupids_a": str(dup_a), "dupids_b": str(dup_b), "many": (many_ids, many_texts)}


def _prep(corpus, src, out, **kw):
    return prepare([corpus[src]], corpus["tok"], str(out), splits=SPLITS, expect_vocab=V, **kw)


def _failed(r, kind="structural"):
    return [c["check"] for c in r.checks if not c["ok"] and c["kind"] == kind]


def test_prepare_and_validate_against_sources(corpus, tmp_path):
    man = _prep(corpus, "dups", tmp_path / "p")
    assert man["duplicates_removed"] == 2 and man["empty_removed"] == 2 and man["docs_kept"] == 1500
    r = validate(str(tmp_path / "p"), [corpus["dups"]], corpus["tok"], expect_vocab=V, a2s_batches=20)
    assert r.ok and _failed(r) == [], r.text()
    assert not r.capacity_ok and _failed(r, "capacity") == [BUDGET_CHECK]  # toy corpus: valid but too small
    names = [c["check"] for c in r.checks]
    for must in ("splits are document-disjoint", "split assignment reproduces from source ids",
                 "re-tokenised sample equals stored tokens", "dedup reproduces document count",
                 "A2s (sampled): zero target positions share a document with their source",
                 "A2s: pool and train are document-disjoint"):
        assert must in names
    assert r.stats["windows_with_boundary"] > 0.9  # short documents: almost every window crosses a boundary


def test_splits_fill_quotas_without_cutting_documents(corpus, tmp_path):
    man = _prep(corpus, "clean", tmp_path / "p")
    for name, quota in SPLITS:
        info = man["splits"][name]
        assert quota <= info["tokens"] < quota + 400  # overshoot at most one document
    total = sum(v["tokens"] for v in man["splits"].values())
    t, _ = load_split(str(tmp_path / "p"), "train")
    assert len(t) == man["splits"]["train"]["tokens"] and total > len(t)
    assert t[-1] == 2


def test_prepare_is_byte_reproducible(corpus, tmp_path):
    a = _prep(corpus, "clean", tmp_path / "a")
    b = _prep(corpus, "clean", tmp_path / "b", workers=2)  # also: multi-process tokenising gives identical output
    for name in a["splits"]:
        assert a["splits"][name] == b["splits"][name]


def test_split_membership_ignores_file_order(corpus, tmp_path):
    """Hash-ordered assignment: shuffling the parquet rows gives the same token streams in every split."""
    a = _prep(corpus, "clean", tmp_path / "a")
    b = _prep(corpus, "shuffled", tmp_path / "b")
    for name in a["splits"]:
        assert a["splits"][name]["sha256_tokens.u16"] == b["splits"][name]["sha256_tokens.u16"], name
        assert a["splits"][name]["docs"] == b["splits"][name]["docs"]


def test_duplicates_under_different_ids_ignore_row_order(corpus, tmp_path):
    """Same text under several ids, in two row orders: every output file (tokens and document ids) is identical."""
    a = _prep(corpus, "dupids_a", tmp_path / "a")
    b = _prep(corpus, "dupids_b", tmp_path / "b")
    assert a["duplicates_removed"] == b["duplicates_removed"] == 41 and a["docs_kept"] == 1500
    for name in a["splits"]:
        assert a["splits"][name] == b["splits"][name], name  # includes sha256 of tokens.u16 and docs.u32
    for src in ("dupids_a", "dupids_b"):
        r = validate(str(tmp_path / ("a" if src == "dupids_a" else "b")), [corpus[src]], corpus["tok"],
                     expect_vocab=V, a2s_batches=5)
        assert r.ok, r.text()


def test_canonical_copy_is_smallest_split_key(corpus, tmp_path):
    from mhfp.prep import _canon_key, _norm_hash, canonical_documents
    canon, _ = canonical_documents([corpus["dupids_b"]])
    ids, texts = corpus["many"]
    best = {}
    for sid, t in zip(ids, texts):
        h, k = _norm_hash(t), _canon_key(sid, t)
        best[h] = min(best.get(h, k), k)
    assert canon == best


def test_manifest_records_resources(corpus, tmp_path):
    man = _prep(corpus, "clean", tmp_path / "p")
    assert man["resources"]["peak_rss_mib"] > 0 and man["resources"]["wall_s"] >= 0
    assert man["docs_kept"] == 1500


def test_tokenizer_mismatch_is_refused(corpus, tmp_path):
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        prepare([corpus["clean"]], corpus["tok"], str(tmp_path / "p"))  # expects the 32K Mistral vocab


def _corrupt(src, dst, name, suffix, fn):
    shutil.copytree(src, dst)
    p = os.path.join(dst, f"{name}.{suffix}")
    dt = np.uint16 if suffix == "tokens.u16" else np.uint32
    a = np.fromfile(p, dtype=dt)
    fn(a)
    a.tofile(p)
    with open(os.path.join(dst, "manifest.json")) as f:
        man = json.load(f)
    man["splits"][name].pop(f"sha256_{suffix}")  # so the structural checks, not the hash, must catch it
    with open(os.path.join(dst, "manifest.json"), "w") as f:
        json.dump(man, f)


def test_validator_catches_eos_inside_document(corpus, tmp_path):
    _prep(corpus, "clean", tmp_path / "p")

    def f(a):
        a[100] = 2
    _corrupt(tmp_path / "p", tmp_path / "bad", "val", "tokens.u16", f)
    failed = _failed(validate(str(tmp_path / "bad"), expect_vocab=V, a2s_batches=5))
    assert "val: no EOS inside a document" in failed


def test_validator_catches_missing_eos(corpus, tmp_path):
    _prep(corpus, "clean", tmp_path / "p")
    t, _ = load_split(str(tmp_path / "p"), "val")
    first_eos = int(np.flatnonzero(np.asarray(t) == 2)[0])

    def f(a):
        a[first_eos] = 7
    _corrupt(tmp_path / "p", tmp_path / "bad", "val", "tokens.u16", f)
    failed = _failed(validate(str(tmp_path / "bad"), expect_vocab=V, a2s_batches=5))
    assert "val: every document ends with EOS" in failed


def test_validator_catches_document_leak_between_splits(corpus, tmp_path):
    _prep(corpus, "clean", tmp_path / "p")
    _, dv = load_split(str(tmp_path / "p"), "val")
    _, dt = load_split(str(tmp_path / "p"), "train")
    leak, last_train = int(dv[0]), int(dt[-1])

    def f(a):  # relabel the last train document as a val document
        a[a == last_train] = leak
    _corrupt(tmp_path / "p", tmp_path / "bad", "train", "docs.u32", f)
    failed = _failed(validate(str(tmp_path / "bad"), expect_vocab=V, a2s_batches=5))
    assert "splits are document-disjoint" in failed


def test_validator_catches_changed_file_via_hash(corpus, tmp_path):
    _prep(corpus, "clean", tmp_path / "p")
    p = tmp_path / "p" / "pool.tokens.u16"
    a = np.fromfile(p, dtype=np.uint16)
    a[5] = (a[5] + 1) % V or 3
    a.tofile(p)
    failed = _failed(validate(str(tmp_path / "p"), expect_vocab=V, a2s_batches=5))
    assert "pool: tokens.u16 matches manifest hash" in failed
