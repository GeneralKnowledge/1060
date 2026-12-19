"""Check the Results scene's catalogue: every quote must appear verbatim in its file at the catalogue's rev, and
every number on a card (value, compare, detail, title) must appear in one of its quotes.

  python3 tools/check_results.py [--repo PATH] [--catalogue results/catalogue.json]
Exit 0 when every card passes. The results source refuses to start on a catalogue that fails.
"""
import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NUM = re.compile(r"\d+(?:\.\d+)?")


def check(cat, repo):
    errors = []
    for i, c in enumerate(cat["cards"]):
        try:
            text = subprocess.run(["git", "-C", repo, "show", f"{cat['rev']}:{c['file']}"], capture_output=True,
                                  text=True, check=True).stdout
        except subprocess.CalledProcessError:
            errors.append(f"card {i}: {c['file']} not found at {cat['rev']}")
            continue
        for q in c["quote"]:
            if q not in text:
                errors.append(f"card {i}: quote not in {c['file']}: {q[:60]}")
        quoted = " ".join(c["quote"])
        names = set(c.get("names", []))
        for n, expr in c.get("derived", {}).items():
            a, b = expr.split("/")
            if a not in quoted or b not in quoted or f"{float(a) / float(b):.{len(n.split('.')[-1])}f}" != n:
                errors.append(f"card {i}: derived {n} = {expr} does not hold or uses numbers not quoted")
        for field in ("value", "compare", "detail", "title"):
            for n in NUM.findall(str(c.get(field, ""))):
                if n not in quoted and n not in names and n not in c.get("derived", {}):
                    errors.append(f"card {i}: number {n} in {field} is not in its quotes")
    return errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.path.dirname(os.path.dirname(HERE)))
    ap.add_argument("--catalogue", default=os.path.join(HERE, "results", "catalogue.json"))
    a = ap.parse_args()
    errs = check(json.load(open(a.catalogue)), a.repo)
    for e in errs:
        print("FAIL", e)
    print("results catalogue:", "OK" if not errs else f"{len(errs)} problems")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
