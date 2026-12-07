"""Why did the agent's edits not land? python3 why_edits.py RUN_DIR: per task, each edit's `old` (start, as repr),
whether it is in the seed file exactly / after stripping line-number prefixes / ignoring indentation, and the reply."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from codebase_tasks import seed_module  # noqa: E402

seed = seed_module()
norm = lambda t: "\n".join(ln.strip() for ln in t.splitlines())  # noqa: E731
for line in (Path(sys.argv[1]) / "transcripts.jsonl").read_text().splitlines():
    r = json.loads(line)
    print(f"\n######## {r['task']}")
    h = r["transcript"][0]
    shown = 0
    for i, m in enumerate(h):
        if m["role"] != "assistant":
            continue
        try:
            a = json.loads(m["content"])
        except Exception:
            print(f"[{i}] not JSON: {m['content'][:200]!r}")
            continue
        res = h[i + 1]["content"].splitlines()[0][:160] if i + 1 < len(h) else ""
        if a.get("action") != "edit":
            print(f"[{i}] {a.get('action')} {a.get('path', '')[:40]} -> {res[:100]}")
            continue
        old = a.get("old", "")
        nonum = "\n".join(re.sub(r"^\s*\d+\s{1,2}", "", ln) for ln in old.splitlines())
        print(f"[{i}] edit exact={seed.count(old) if old else 0} nonum={seed.count(nonum) if nonum else 0} "
              f"ws={norm(seed).count(norm(old)) if old.strip() else 0} -> {res}")
        if shown < 3:
            print("     old: " + repr(old[:300]))
            print("     new: " + repr(a.get("content", "")[:200]))
            shown += 1
