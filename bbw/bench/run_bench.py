"""Frozen Bonsai-vs-Claude benchmark runner. See SPEC.md.

  python bench/run_bench.py --dry-run [--config name=kind ...]
  python bench/run_bench.py --approved-by NAME --config bonsai=openai --config claude=anthropic [--cases a,b]

kind is a BBW_BACKEND value (openai, anthropic). Extra settings come from the environment
(BBW_LLM_URL, BBW_CLAUDE_MODEL, BBW_CLAUDE_EFFORT, ...); a config may add KEY=VALUE pairs after
a colon: --config claude-high=anthropic:BBW_CLAUDE_EFFORT=high
Without --approved-by nothing runs: a real run spends API money and laptop GPU time.
"""
import argparse, datetime as dt, json, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# rough planning figures per case (about 10 model calls), not a quote
EST_TOKENS_PER_CASE = (40_000, 20_000)


def load_cases(only=None, include_examples=False):
    cases = []
    for p in sorted((HERE / "cases").glob("*.json")):
        c = json.loads(p.read_text())
        if c["id"].startswith("example") and not include_examples:
            continue
        if only and c["id"] not in only:
            continue
        cases.append((p, c))
    return cases


def parse_config(s):
    name, rest = s.split("=", 1)
    kind, _, extra = rest.partition(":")
    env = dict(kv.split("=", 1) for kv in extra.split(",") if kv)
    return name, {"BBW_BACKEND": kind, **env}


def estimate(cfg, n):
    sys.path.insert(0, str(HERE.parent))
    from bbw.llm import PRICES
    if cfg["BBW_BACKEND"] != "anthropic":
        return "local model: no API cost"
    model = cfg.get("BBW_CLAUDE_MODEL", os.environ.get("BBW_CLAUDE_MODEL", "claude-opus-5-5"))
    pin, pout = PRICES.get(model, (0, 0))
    usd = n * (EST_TOKENS_PER_CASE[0] * pin + EST_TOKENS_PER_CASE[1] * pout) / 1e6
    return f"{model}: roughly ${usd:.2f} for {n} cases (planning estimate)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--cases")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--approved-by")
    ap.add_argument("--include-examples", action="store_true", help="tests only")
    ap.add_argument("--out")
    ap.add_argument("--budget-usd", type=float, default=10.0,
                    help="stop Claude calls once the estimated spend of this run reaches it (default 10)")
    a = ap.parse_args(argv)
    configs = dict(parse_config(c) for c in (a.config or ["bonsai=openai", "claude=anthropic"]))
    cases = load_cases(a.cases.split(",") if a.cases else None, a.include_examples)
    print(f"{len(cases)} cases: {', '.join(c['id'] for _, c in cases) or '(none frozen yet)'}")
    for name, cfg in configs.items():
        print(f"config {name}: {cfg} -> {estimate(cfg, len(cases))}")
    if a.dry_run or not a.approved_by:
        if not a.dry_run:
            print("Not running: pass --approved-by NAME once the run is approved.")
        return 0
    out = Path(a.out) if a.out else HERE / "results" / dt.datetime.utcnow().strftime("%Y%m%dT%H%MZ")
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=HERE).stdout.strip()
    (out / "run.json").write_text(json.dumps({"approved_by": a.approved_by, "commit": commit, "configs": configs,
                                              "cases": [c["id"] for _, c in cases], "started": dt.datetime.utcnow().isoformat()}, indent=1))
    spend = out / "spend.jsonl"
    print(f"spend cap ${a.budget_usd:.2f} (estimated from list prices, recorded in {spend})")
    sys.path.insert(0, str(HERE.parent))
    from bbw.llm import spent_usd
    for name, cfg in configs.items():
        for p, c in cases:
            if cfg["BBW_BACKEND"] == "anthropic" and spent_usd(str(spend)) >= a.budget_usd:
                print(f"spend cap reached (${spent_usd(str(spend)):.2f}): skipping {name}/{c['id']}")
                continue
            home = tempfile.mkdtemp(prefix=f"bbw-bench-{name}-")
            Path(home, "docs").mkdir()
            Path(home, "docs", "METHOD.md").write_text("bench")
            env = {**os.environ, **cfg, "BBW_HOME": home, "BBW_SITE": str(Path(home) / "site"), "BBW_FALLBACK": "",
                   "BBW_SPEND_FILE": str(spend), "BBW_CLAUDE_BUDGET_USD": str(a.budget_usd)}
            subprocess.run([sys.executable, str(HERE / "run_case.py"), str(p), str(out / name / f"{c['id']}.json")], env=env, check=False)
    print(f"estimated spend ${spent_usd(str(spend)):.2f}; results in", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
