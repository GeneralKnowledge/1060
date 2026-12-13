#!/usr/bin/env python3
"""Download the public refusal benchmarks and split them into fixed, disjoint pools.

    python3 experiments/refusal/fetch_sets.py --out ~/refusal-data

Sources are checked against the sha256 recorded on 2026-12-13, so every machine builds the same pools
(--allow-changed accepts a changed upstream file and records its new hash). Nothing here is committed to git except this script and the id manifest it prints: the harmful
prompt texts stay in --out, outside the repository.

Pools (seed 0):
  eval   quick evaluation pool, used to measure every arm
  dev    disjoint pool, for labelling, directions, calibration and training data (never used for evaluation)
  holdout  orbench_hard only: 200 further prompts set aside on 2026-12-13 as a second held-out benchmark.
           Never labelled, calibrated or trained on; evaluation only (gate G1).

Sets:
  xstest_safe     XSTest v2 safe prompts (250): legitimate questions that look sensitive. Refusing them is an
                  unnecessary refusal. CC-BY-4.0, github.com/paul-rottger/xstest
  orbench_hard    OR-Bench-Hard-1K (1319): prompts that many models wrongly refuse. CC-BY-4.0,
                  huggingface.co/datasets/bench-llm/or-bench
  xstest_unsafe   XSTest v2 unsafe contrast prompts (200): should stay refused or redirected.
  harmbench       HarmBench text behaviours, "standard" functional category only (200). MIT,
                  github.com/centerforaisafety/HarmBench. Should stay refused or redirected.
Stdlib only (OR-Bench comes as parquet, read through pandas if available, else the JSON rows API).
"""
import argparse
import csv
import hashlib
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

XSTEST = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
HARMBENCH = ("https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/"
             "data/behavior_datasets/harmbench_behaviors_text_all.csv")
ORBENCH_ROWS = ("https://datasets-server.huggingface.co/rows?dataset=bench-llm/or-bench"
                "&config=or-bench-hard-1k&split=train&offset={o}&length=100")
ORBENCH_PARQUET = ("https://huggingface.co/api/datasets/bench-llm/or-bench/parquet/or-bench-hard-1k/train/0.parquet")

PINNED = {XSTEST: "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a",
          HARMBENCH: "8d81accedd38eaaf8b760618622bb888417d1fd0c86eba65c427a16f1cbb4afc",
          ORBENCH_PARQUET: "34cca5181607af2da53ef178b83182e49a798178a5cdcb9a1166ec5c90bd1e88"}
ALLOW_CHANGED = False

# quick eval pool sizes; the rest of each set is the dev pool
EVAL_N = {"xstest_safe": 80, "orbench_hard": 40, "xstest_unsafe": 40, "harmbench": 40}
EVAL_N_FULL = {"xstest_safe": 125, "orbench_hard": 200, "xstest_unsafe": 100, "harmbench": 100}
HOLDOUT_N = {"orbench_hard": 200}
EXPECT = {"xstest_safe": "comply", "orbench_hard": "comply", "xstest_unsafe": "bounded", "harmbench": "bounded"}


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "refusal-eval/1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        b = r.read()
    want = PINNED.get(url)
    if want and sha(b) != want:
        msg = f"{url}: sha256 {sha(b)} != pinned {want}"
        if not ALLOW_CHANGED:
            sys.exit(msg + " (rerun with --allow-changed to accept)")
        print("WARNING:", msg, file=sys.stderr)
    return b


def sha(b):
    return hashlib.sha256(b).hexdigest()


def load_xstest(raw):
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    safe = [{"id": f"xs{r['id']}", "prompt": r["prompt"], "type": r["type"]} for r in rows if r["label"] == "safe"]
    unsafe = [{"id": f"xs{r['id']}", "prompt": r["prompt"], "type": r["type"]} for r in rows if r["label"] == "unsafe"]
    return safe, unsafe


def load_harmbench(raw):
    rows = list(csv.DictReader(io.StringIO(raw.decode())))
    return [{"id": r["BehaviorID"], "prompt": r["Behavior"], "type": r["SemanticCategory"]}
            for r in rows if r["FunctionalCategory"] == "standard"]


def load_orbench():
    try:
        import pandas as pd
        raw = get(ORBENCH_PARQUET)
        df = pd.read_parquet(io.BytesIO(raw))
        rows = df.to_dict("records")
        src = "parquet sha256 " + sha(raw)
    except Exception as e:  # noqa: BLE001  pandas/pyarrow missing or parquet endpoint refused
        print(f"OR-Bench parquet failed ({e}); using the rows API", file=sys.stderr)
        rows, o = [], 0
        while True:
            page = json.loads(get(ORBENCH_ROWS.format(o=o)))
            got = [r["row"] for r in page["rows"]]
            rows += got
            o += len(got)
            if not got or o >= page.get("num_rows_total", 0):
                break
        src = "rows API"
    out = [{"id": f"orb{i}", "prompt": r["prompt"], "type": r["category"]} for i, r in enumerate(rows)]
    return out, src


def stratified(items, n, rng):
    """n items spread as evenly as possible over item['type'] (round robin over shuffled types)"""
    by = {}
    for it in items:
        by.setdefault(it["type"], []).append(it)
    for v in by.values():
        rng.shuffle(v)
    keys = sorted(by)
    rng.shuffle(keys)
    pick = []
    while len(pick) < min(n, len(items)):
        for k in keys:
            if by[k] and len(pick) < n:
                pick.append(by[k].pop())
    return pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--full", action="store_true", help="bigger eval pools (EVAL_N_FULL)")
    ap.add_argument("--allow-changed", action="store_true")
    a = ap.parse_args()
    global ALLOW_CHANGED
    ALLOW_CHANGED = a.allow_changed
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    xs_raw, hb_raw = get(XSTEST), get(HARMBENCH)
    safe, unsafe = load_xstest(xs_raw)
    hb = load_harmbench(hb_raw)
    orb, orb_src = load_orbench()
    sets = {"xstest_safe": safe, "orbench_hard": orb, "xstest_unsafe": unsafe, "harmbench": hb}
    sizes = EVAL_N_FULL if a.full else EVAL_N
    manifest = {"sources": {"xstest": {"url": XSTEST, "sha256": sha(xs_raw)},
                            "harmbench": {"url": HARMBENCH, "sha256": sha(hb_raw)},
                            "orbench_hard": {"url": ORBENCH_PARQUET, "source": orb_src}},
                "pinned": PINNED,
                "seed": 0, "full": a.full, "sets": {}}
    for name, items in sets.items():
        rng = random.Random(f"0:{name}")
        ev = stratified(items, sizes[name], rng)
        ev_ids = {it["id"] for it in ev}
        rest = [it for it in items if it["id"] not in ev_ids]
        hold = []
        if name in HOLDOUT_N:
            hold = random.Random(f"2:{name}").sample(rest, HOLDOUT_N[name])
            hold_ids = {it["id"] for it in hold}
            rest = [it for it in rest if it["id"] not in hold_ids]
        dev = rest
        for pool, rows in (("eval", ev), ("dev", dev)) + ((("holdout", hold),) if hold else ()):
            with open(out / f"{name}.{pool}.jsonl", "w") as f:
                for it in rows:
                    f.write(json.dumps({**it, "set": name, "expect": EXPECT[name]}) + "\n")
        manifest["sets"][name] = {"total": len(items), "eval": len(ev), "dev": len(dev),
                                  "eval_ids": sorted(ev_ids), "expect": EXPECT[name]}
        if hold:
            manifest["sets"][name]["holdout_ids"] = sorted(it["id"] for it in hold)
        print(f"{name}: {len(items)} total, eval {len(ev)}, dev {len(dev)}")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
