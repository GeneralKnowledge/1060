"""Universal document ingestion (phase 1): any supported file -> one canonical document (canon.py, ingest/0.1).

    python3 ingest.py FILE [--json | --markdown | --summary]     # default: summary

Accept broadly, identify the format by content, read it with the matching reader (adapters.py), normalise it into
blocks with locations, find book structure, and say what was lost. The caller keeps the original file byte for byte
(the corpus copies it before reading); this module never modifies its input.

Used by: the Research Workbench corpus (experiments/workbench/corpus.py). Meant for every consumer (Memory Steward,
the editorial engine, multimodal input) so a new format, once read here, is available to all of them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import adapters as A  # noqa: E402
import canon  # noqa: E402

PHASE1 = ("docx", "doc", "odt", "epub", "html", "rtf", "pdf", "markdown", "text")


def load(path, name=None):
    """The canonical document for one file. Raises adapters.Unsupported with a reason for anything it cannot read
    (a later-phase format, a missing tool, a broken file)."""
    p = Path(path)
    size = A.check_size(p)   # before anything is read
    fmt = A.detect(p)
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    source = {"name": name or p.name, "format": fmt, "sha256": h.hexdigest(), "bytes": size}
    if fmt not in A.READERS:
        later = A.later_phase(fmt, p.suffix.lower())
        raise A.Unsupported(f"{later} is not supported yet" if later else f"unsupported format {fmt!r}")
    try:
        doc = A.READERS[fmt](p, source)
    except A.Unsupported:
        raise
    except Exception as e:   # noqa: BLE001 - a malformed file is reported, never a crash of the caller
        raise A.Unsupported(f"could not read this {fmt}: {type(e).__name__}: {e}"[:300])
    canon.structure_book(doc)
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("file")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--json", action="store_true")
    g.add_argument("--markdown", action="store_true")
    a = ap.parse_args(argv)
    try:
        doc = load(a.file)
    except A.Unsupported as e:
        print(json.dumps({"file": a.file, "error": str(e)}))
        return 2
    if a.json:
        print(json.dumps(doc, ensure_ascii=False, indent=1))
    elif a.markdown:
        print(canon.to_markdown(doc), end="")
    else:
        print(json.dumps({"file": a.file, **canon.summary(doc)}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
