"""Checks fixtures/ against the draft identity/0.1 schema with the contracts validator (stdlib).
Run: python3 experiments/entity/check_fixtures.py"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CONTRACTS = os.path.join(os.path.dirname(HERE), "contracts")
sys.path.insert(0, CONTRACTS)
from validator import Schemas  # noqa: E402


def main():
    s = Schemas(os.path.join(CONTRACTS, "schemas"))
    with open(os.path.join(HERE, "schemas", "identity.schema.json"), encoding="utf-8") as f:
        doc = json.load(f)
    s._audit(doc, "identity.schema.json")          # same keyword subset as the other contracts
    s.docs["identity.schema.json"] = doc
    bad = 0
    files = sorted(f for f in os.listdir(os.path.join(HERE, "fixtures")) if f.endswith(".json"))   # pathways/ has its own test
    for name in files:
        with open(os.path.join(HERE, "fixtures", name), encoding="utf-8") as f:
            fx = json.load(f)
        errs = s.errors(fx["def"], fx["value"])
        ok = (not errs) == fx["valid"]
        bad += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: expected {'valid' if fx['valid'] else 'invalid'}"
              + ("" if ok or not errs else f" ({errs[0]})"))
    print(f"{len(files) - bad}/{len(files)} fixtures as labelled")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
