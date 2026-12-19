"""Ingestion check: the same book in several formats must give the same chapters, in the same order, and the same
passages must be found in the same chapter (and, for formats with paragraph structure, the same paragraph).

    python3 equivalence.py REFERENCE.docx OTHER.epub OTHER.pdf ... [--samples 8] [--json]

Extraction is measured here on its own, before any model reads anything: a passage the reader lost or moved is a
reader fault, not a comprehension failure. Sampled passages are whole sentences of the reference (deterministic:
evenly spaced through each chapter).
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest  # noqa: E402


def norm(s):
    s = s.lower().replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("\u2014", " - ").replace("\u2013", "-").replace("\u00a0", " ")
    s = re.sub(r"[*_`]", "", s)
    s = re.sub(r"[^\w'\- ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def chapters(doc):
    """{chapter: [(para, text)]} for the story; apparatus left out."""
    out = {}
    for b in doc["blocks"]:
        loc = b.get("loc") or {}
        if b["type"] in ("heading", "page_break", "footnote", "comment") or loc.get("chapter") is None:
            continue
        out.setdefault(loc["chapter"], []).append((loc.get("para"), b["text"]))
    return out


def sample(chs, n):
    out = []
    for ch, paras in sorted(chs.items()):
        cands = []
        for para, t in paras:
            for s in re.split(r"(?<=[.!?”])\s+", t):
                if len(s.split()) >= 8:
                    cands.append((para, s))
        if not cands:
            continue
        step = max(1, len(cands) // n)
        out += [(ch, para, s) for para, s in cands[::step][:n]]
    return out


def compare(ref, other, samples):
    a, b = chapters(ref), chapters(other)
    res = {"format": other["source"]["format"], "chapters_ref": len(a), "chapters": len(b),
           "same_chapters": sorted(a) == sorted(b), "missing": sorted(set(a) - set(b)),
           "extra": sorted(set(b) - set(a)), "per_chapter": {}}
    sims, wr = [], []
    for ch in sorted(set(a) & set(b)):
        ta = norm(" ".join(t for _, t in a[ch])).split()
        tb = norm(" ".join(t for _, t in b[ch])).split()
        sim = difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio()
        sims.append(sim)
        wr.append(len(tb) / max(1, len(ta)))
        res["per_chapter"][ch] = {"words_ref": len(ta), "words": len(tb), "similarity": round(sim, 4)}
    found = same_ch = same_para = 0
    misses = []
    for ch, para, s in samples:
        ns = norm(s)
        where = [c for c, paras in b.items() if ns in norm(" ".join(t for _, t in paras))]
        if where:
            found += 1
            if ch in where:
                same_ch += 1
                if any(p == para and ns in norm(t) for p, t in b[ch]):
                    same_para += 1
        elif len(misses) < 5:
            misses.append({"chapter": ch, "para": para, "sentence": s[:120]})
    n = len(samples) or 1
    res.update({"text_similarity_min": round(min(sims), 4) if sims else None,
                "text_similarity_mean": round(sum(sims) / len(sims), 4) if sims else None,
                "word_ratio_min": round(min(wr), 4) if wr else None, "word_ratio_max": round(max(wr), 4) if wr else None,
                "passages": len(samples), "found": found, "same_chapter": same_ch, "same_paragraph": same_para,
                "found_rate": round(found / n, 4), "same_chapter_rate": round(same_ch / n, 4),
                "same_paragraph_rate": round(same_para / n, 4), "misses": misses,
                "losses": other["losses"]})
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("reference")
    ap.add_argument("others", nargs="+")
    ap.add_argument("--samples", type=int, default=8, help="sentences per chapter")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    ref = ingest.load(a.reference)
    smp = sample(chapters(ref), a.samples)
    rows = [compare(ref, ingest.load(o), smp) for o in a.others]
    if a.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False))
        return
    print(f"reference {a.reference}: {len(chapters(ref))} chapters, {len(smp)} sampled sentences")
    print("| format | chapters | same set | text similarity min / mean | words min-max ratio | found | same chapter | same paragraph |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['format']} | {r['chapters']} | {r['same_chapters']} | {r['text_similarity_min']} / "
              f"{r['text_similarity_mean']} | {r['word_ratio_min']}-{r['word_ratio_max']} | {r['found_rate']:.1%} | "
              f"{r['same_chapter_rate']:.1%} | {r['same_paragraph_rate']:.1%} |")
    for r in rows:
        if r["misses"]:
            print(f"\n{r['format']} misses (first {len(r['misses'])}):")
            for m in r["misses"]:
                print(f"  ch {m['chapter']} ¶{m['para']}: {m['sentence']}")


if __name__ == "__main__":
    main()
