"""Make a copy of the static export (out/) that works from any folder: absolute
links and asset paths become relative, directory links point at index.html.
Usage: python3 scripts/preview.py out preview"""
import os, re, shutil, sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if dst.exists():
    shutil.rmtree(dst)
shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.txt"))
# hosts that reserve names starting with "_" get the assets under next/ instead of _next/
shutil.move(dst / "_next", dst / "next")
for f in list(dst.rglob("*.js")) + list(dst.rglob("*.css")) + list(dst.rglob("*.html")):
    f.write_text(f.read_text().replace("/_next/", "/next/"))
for f in dst.rglob("*.html"):
    up = "../" * (len(f.relative_to(dst).parts) - 1) or "./"
    t = f.read_text()

    def fix(m):
        attr, path = m.group(1), m.group(2)
        if path.startswith("//"):
            return m.group(0)
        p = path.lstrip("/")
        base, frag = (p.split("#", 1) + [""])[:2]
        if base == "" or base.endswith("/"):
            base += "index.html"
        return f'{attr}="{up}{base}{"#" + frag if frag else ""}"'
    t = re.sub(r'(href|src)="(/[^"]*)"', fix, t)
    if f.name == "index.html" and f.parent == dst:
        t = t.replace("</title>", '</title><meta name="claude:search" content="Preview of BBW, a parody news-analysis website with a newspaper look. It shows BBC-style UK stories examined claim by claim, a neutral rewrite, findings with evidence, and a fairness tally. The three stories are fictional demonstrations.">', 1)
    f.write_text(t)
print("ok", dst)
