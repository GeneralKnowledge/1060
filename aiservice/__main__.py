"""python -m aiservice profiles | ready [--profile P] [--probe] [--json] | summary RECORDS.jsonl"""
from __future__ import annotations

import argparse
import json
import sys

from . import check_ready, get_profile, load_profiles, read_records, summarise
from .errors import AIServiceError


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m aiservice")
    ap.add_argument("--profiles-file")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profiles", help="list profiles (built-in + file)")
    r = sub.add_parser("ready", help="readiness check; exit 0 when ready")
    r.add_argument("--profile")
    r.add_argument("--base-url")
    r.add_argument("--probe", action="store_true", help="also send two tiny completions (answer + JSON schema)")
    r.add_argument("--timeout", type=float, default=10.0)
    r.add_argument("--json", action="store_true")
    s = sub.add_parser("summary", help="totals per profile from a records JSONL file")
    s.add_argument("path")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "profiles":
            for name, p in sorted(load_profiles(a.profiles_file).items()):
                print(f"{name:20} {p.server:8} {p.base_url}  model={p.model}")
            return 0
        if a.cmd == "summary":
            print(json.dumps(summarise(read_records(a.path)), indent=2))
            return 0
        prof = get_profile(a.profile, a.profiles_file, base_url=a.base_url)
        rep = check_ready(prof, probe=a.probe, timeout=a.timeout)
    except AIServiceError as e:
        print(f"error ({e.kind}): {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print(f"{rep['profile']}: {rep['status']} ({'ready' if rep['ready'] else 'NOT ready'})  {rep['base_url']}")
        for k in ("health", "models", "answer", "json"):
            if k in rep:
                v = rep[k]
                print(f"  {k:7} {'ok ' if v['ok'] else 'FAIL'} {v['ms']} ms  "
                      + (v.get("error", "") or json.dumps({x: y for x, y in v.items() if x not in ('ok', 'ms', 'body')})))
        for name, c in sorted(rep["capabilities"].items()):
            print(f"  cap {name:18} {c['status']:13} {c['evidence']}")
        for w in rep["warnings"]:
            print(f"  warning: {w}")
    return 0 if rep["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
