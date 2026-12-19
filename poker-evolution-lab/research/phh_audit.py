"""PHH audit: parse and fully replay hand histories through PokerKit (rules authority). Usage: python -I research/phh_audit.py <phh-dataset checkout>"""
import collections, glob, json, sys, time
from pokerkit import HandHistory
root = sys.argv[1]
files = sorted(glob.glob(f"{root}/data/pluribus/**/*.phh", recursive=True)) + sorted(glob.glob(f"{root}/data/wsop/**/*.phh", recursive=True))
c = collections.Counter(); errs = collections.Counter(); seen = set(); ex = []
t = time.time()
for f in files:
    src = "pluribus" if "/pluribus/" in f else "wsop"
    try:
        with open(f, "rb") as fh:
            hh = HandHistory.load(fh)
        c[f"{src}:parsed"] += 1
        c[f"{src}:variant:{hh.variant}"] += 1
        c[f"{src}:players:{len(hh.starting_stacks)}"] += 1
        key = (tuple(hh.actions), tuple(hh.starting_stacks))
        if key in seen: c[f"{src}:duplicate"] += 1
        seen.add(key)
        n = 0
        for state in hh:  # full replay through PokerKit's rules engine
            n += 1
        c[f"{src}:replayed"] += 1
        bb = max(hh.blinds_or_straddles) if hh.blinds_or_straddles else None
        if bb: c[f"{src}:stack_bb:{int(min(hh.starting_stacks)/bb)}-{int(max(hh.starting_stacks)/bb)}"] += 1
    except Exception as e:
        errs[f"{src}:{type(e).__name__}:{str(e)[:80]}"] += 1
out = {"files": len(files), "counts": dict(sorted(c.items())), "errors": dict(errs.most_common(10)), "seconds": round(time.time()-t,1)}
print(json.dumps(out, indent=1))
