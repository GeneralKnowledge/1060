"""Short paste-back report for an agent run: python3 report.py RUN_DIR > RUN_DIR/report.txt"""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else {}
for tag, s in summary.items():
    print(f"== {tag}: hidden {s['hidden_pass']}/{s['tasks']}, said done {s['said_done']}, own tests pass "
          f"{s['own_tests_pass']}, invalid {s['invalid_actions']}, gen {s['gen_tok_s']} tok/s, "
          f"draft accept {s['draft_accept']}, load {s['load_s']} s, wall {s['wall_s']} s")
for line in (out / "runs.jsonl").read_text().splitlines():
    r = json.loads(line)
    print(f"\n-- {r['model']} {r['task']}: hidden {'PASS' if r['hidden_pass'] else 'FAIL'} "
          f"({r['hidden_tests']} tests, {r['hidden_failed']} failed), ended '{r['finished']}' after {r['steps']} steps, "
          f"{r['wall_s']} s, {r['gen_tokens']} tokens, {r.get('gen_tok_s')} tok/s, own tests "
          f"{'pass' if r['own_tests_pass'] else 'fail'}, invalid {r['invalid']}")
    print("   actions: " + " | ".join(r["actions"]))
    print("   files: " + ", ".join(f"{n} ({len(c.splitlines())} lines)" for n, c in sorted(r["files"].items())))
    if not r["hidden_pass"]:
        fails = [ln for ln in r["hidden_tail"].splitlines() if ln.startswith(("FAIL:", "ERROR:", "AssertionError"))]
        print("   hidden: " + (" / ".join(fails[:8]) or r["hidden_tail"][-300:].replace("\n", " / ")))
