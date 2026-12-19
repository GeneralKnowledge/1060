"""Score a benchmark run against the gold labels. No overall score: one table per metric.
Usage: python bench/score.py bench/results/<time>  -> SUMMARY.md, rating_sheet.csv"""
import csv, json, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def score_case(res, gold):
    st, art = res.get("state") or {}, res.get("article") or {}
    claims = [c for c in st.get("claims", []) if c.get("grounded")]
    findings = st.get("findings", [])            # findings that survived the Skeptic
    overruled = st.get("overruled", [])
    m = {"final_state": res.get("final_state"), "seconds": res.get("seconds")}
    # claim extraction
    def match(k):
        return next((c for c in claims if set(c.get("sentences", [])) & set(k["sentences"])), None)
    km = {k["id"]: match(k) for k in gold["key_claims"]}
    worthy_sent = {s for k in gold["key_claims"] for s in k["sentences"]}
    m["claim_recall"] = (sum(v is not None for v in km.values()), len(km))
    m["claim_precision"] = (sum(bool(set(c.get("sentences", [])) & worthy_sent) for c in claims), len(claims))
    # verdicts: evidence findings on the matched claim
    lab = {}
    for f in findings:
        if f.get("assessment") == "evidence" and f.get("label"):
            for cid in f.get("claims", []):
                lab[cid] = f["label"]
    ok = sum(1 for k, v in gold["verdicts"].items() if km.get(k) and lab.get(km[k]["id"]) == v)
    m["verdict_accuracy"] = (ok, len(gold["verdicts"]))
    probs = [f for f in findings if f.get("polarity") != "credit"]
    fine = {x["target"] for x in gold.get("fine", [])}
    wrong_ref = sum(1 for k, v in gold["verdicts"].items() if v == "SUPPORTED" and km.get(k) and lab.get(km[k]["id"]) == "REFUTED")
    m["false_accusations"] = sum(f.get("target") in fine for f in probs) + wrong_ref
    hit = lambda g, fs: any(f.get("assessment") == g["assessment"] and f.get("target") == g["target"] for f in fs)
    m["missed_problems"] = (sum(not hit(g, probs) for g in gold["problems"]), len(gold["problems"]))
    m["credits_found"] = (sum(hit(g, [f for f in findings if f.get("polarity") == "credit"]) for g in gold["credits"]), len(gold["credits"]))
    gold_prob = {(g["assessment"], g["target"]) for g in gold["problems"]}
    m["skeptic_good_overturns"] = sum((f.get("assessment"), f.get("target")) not in gold_prob for f in overruled)
    m["skeptic_bad_overturns"] = sum((f.get("assessment"), f.get("target")) in gold_prob for f in overruled)
    m["skeptic_weakened"] = sum((f.get("skeptic") or {}).get("verdict") == "weakened" for f in findings)
    rw = " ".join(s.get("text", "") for s in (st.get("rewrite_checked") or {}).get("sentences", []))
    m["must_keep"] = (sum(x in rw for x in gold.get("must_keep", [])), len(gold.get("must_keep", [])))
    gates = {}
    for r in st.get("rejected", []):
        g = r["gate"].split(" ")[0].split(":")[0]
        gates[g] = gates.get(g, 0) + 1
    for r in st.get("rewrite_rejected", []) or []:
        for x in r["reasons"]:
            g = x.split(" ")[0]
            gates[g] = gates.get(g, 0) + 1
    m["gate_failures"] = gates
    m["status_ok"] = st.get("status") == gold.get("expected_status")
    calls = st.get("calls", [])
    m["cost_usd"] = round(sum(c.get("cost_usd") or 0 for c in calls), 4)
    m["tokens"] = (sum(c.get("input_tokens") or 0 for c in calls), sum(c.get("output_tokens") or 0 for c in calls))
    m["evidence_items"] = [{"claim": e.get("claim"), "doc": e.get("doc"), "snippet": e.get("snippet"), "label": e.get("label")}
                           for e in st.get("evidence", [])]
    return m


def fmt(v):
    if isinstance(v, tuple):
        return f"{v[0]}/{v[1]}"
    if isinstance(v, dict):
        return ", ".join(f"{k} {n}" for k, n in sorted(v.items())) or "none"
    return str(v)


def main(run_dir):
    run_dir = Path(run_dir)
    gold = {json.loads(p.read_text())["id"]: json.loads(p.read_text()) for p in (HERE / "cases").glob("*.json")}
    scores = {}
    for cfg in sorted(d for d in run_dir.iterdir() if d.is_dir()):
        for p in sorted(cfg.glob("*.json")):
            res = json.loads(p.read_text())
            scores.setdefault(cfg.name, {})[res["case"]] = score_case(res, gold[res["case"]])
    keys = ["final_state", "status_ok", "claim_recall", "claim_precision", "verdict_accuracy", "false_accusations",
            "missed_problems", "credits_found", "skeptic_good_overturns", "skeptic_bad_overturns", "skeptic_weakened",
            "must_keep", "gate_failures", "cost_usd", "tokens", "seconds"]
    lines = [f"# Benchmark scores: {run_dir.name}", "", "No overall score. Counts are shown as found/possible.", ""]
    cases = sorted({c for s in scores.values() for c in s})
    for k in keys:
        lines += [f"## {k}", "", "| case | " + " | ".join(scores) + " |", "|---|" + "---|" * len(scores)]
        lines += [f"| {c} | " + " | ".join(fmt(scores[cfg].get(c, {}).get(k, "-")) for cfg in scores) + " |" for c in cases]
        lines.append("")
    (run_dir / "SUMMARY.md").write_text("\n".join(lines))
    # blind relevance sheet: backend names hidden behind shuffled ids
    rows = [(cfg, c, e) for cfg, s in scores.items() for c, m in s.items() for e in m["evidence_items"]]
    random.Random(7).shuffle(rows)
    with open(run_dir / "rating_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "case", "claim", "snippet", "label", "relevant (y/n)"])
        key = {}
        for i, (cfg, c, e) in enumerate(rows, 1):
            w.writerow([i, c, e["claim"], e["snippet"], e["label"], ""])
            key[i] = cfg
    (run_dir / "rating_key.json").write_text(json.dumps(key))
    print(f"wrote {run_dir / 'SUMMARY.md'} and rating_sheet.csv ({len(rows)} evidence items)")
    return scores


if __name__ == "__main__":
    main(sys.argv[1])
