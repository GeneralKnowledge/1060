"""Prove the book benchmark's answer key against the manuscript before any run.

For every evidence quote in the gold file (and the practice file), two checks:
  1. location: the quote is in the canonical document's block at that chapter and paragraph
     (experiments/ingest, the same numbering the corpus uses);
  2. corpus: RW1's own quote check (corpus.check_quote) accepts it in the chunk that holds that paragraph,
     under the question's reading position (upto=N narrative), i.e. the check a model's claim would face.
Also: ids unique, categories match the quotas, auto-graded questions have keys, 'upto' questions cite nothing
past their chapter. Exit 1 on any problem.

    python3 experiments/workbench/book/check_gold.py --book ~/ides/exports/Ides_Book1_FULL_Ch01-38.docx
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1] / "ingest"))

import corpus as C        # noqa: E402
import ingest as I        # noqa: E402


def para_index(doc):
    idx = {}
    for b in doc["blocks"]:
        loc = b.get("loc") or {}
        if b["type"] != "heading" and loc.get("chapter") is not None and loc.get("para") is not None \
                and not loc.get("apparatus"):
            idx[(loc["chapter"], loc["para"])] = b["text"]
    return idx


def chunk_for(con, chapter, para):
    for r in con.execute("SELECT chunk_id, loc FROM chunks ORDER BY n"):
        loc = json.loads(r["loc"]) if r["loc"] else None
        if loc and loc.get("chapter") == chapter and loc.get("paras") and loc["paras"][0] <= para <= loc["paras"][1]:
            return r["chunk_id"]
    return None


def check_file(path, idx, cor, quotas=None):
    data = json.loads(Path(path).read_text())
    qs = data["questions"]
    probs = []
    ids = [q["id"] for q in qs]
    if len(set(ids)) != len(ids):
        probs.append("duplicate ids")
    if quotas:
        from collections import Counter
        got = Counter(q["category"] for q in qs)
        if dict(got) != quotas:
            probs.append(f"category counts {dict(got)} != quotas {quotas}")
    con = cor._con()
    n = 0
    for q in qs:
        if q["grade"] == "auto" and not (q.get("keys") or q.get("order")):
            probs.append(f"{q['id']}: auto-graded but no keys")
        scope = {"narrative": True}
        if q.get("upto") is not None:
            scope["upto"] = q["upto"]
        for e in q["evidence"]:
            n += 1
            ch, p, quote = e["chapter"], e["para"], e["quote"]
            if q.get("upto") is not None and ch > q["upto"]:
                probs.append(f"{q['id']}: cites chapter {ch} past its reading position {q['upto']}")
            text = idx.get((ch, p))
            if text is None:
                probs.append(f"{q['id']}: no paragraph {ch}:{p}")
                continue
            if C.norm_text(quote) not in C.norm_text(text):
                probs.append(f"{q['id']}: quote not in {ch}:{p}: {quote[:60]!r}")
                continue
            cid = chunk_for(con, ch, p)
            ok, detail = cor.check_quote(cid, quote, scope=scope) if cid else (False, "no chunk")
            if not ok:
                probs.append(f"{q['id']}: corpus check failed at {ch}:{p}: {detail}")
    return qs, n, probs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--book", required=True, help="the manuscript (DOCX, or any format experiments/ingest reads)")
    a = ap.parse_args()
    doc = I.load(a.book)
    idx = para_index(doc)
    with tempfile.TemporaryDirectory() as tmp:
        cor = C.Corpus(tmp)
        cor.add_file(a.book)
        gold = json.loads((HERE / "ides_gold.json").read_text())
        bad = 0
        for f, quotas in (("ides_gold.json", gold["quotas"]), ("ides_practice.json", None)):
            qs, n, probs = check_file(HERE / f, idx, cor, quotas)
            print(f"{f}: {len(qs)} questions, {n} evidence quotes, {len(probs)} problems")
            for p in probs:
                print("  " + p)
            bad += len(probs)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
