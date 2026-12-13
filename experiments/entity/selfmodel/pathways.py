"""Resident integration contract (pathway/0.1, frozen 2026-12-13; changes need pathway/0.2): the six decision interfaces a resident loop must call for the
dimensions that L1.5 could only probe. Each call takes a request (inputs) and the entity's dimensions, and returns a
decision record. A resident logs that record; `conform()` re-evaluates every logged record from its own inputs. So a
resident that only imports the personality data, or writes decisions some other way, fails conformance: it has to
actually use the pathway.

Determinism: each decision draws from its own generator, seeded by (pathway, decision_id, seed). The same request
gives the same decision whatever was decided before it, in any order and in any process. The math is
selfmodel.policy's (the L1.5 behavioural reference), except agenda, which adds competing priorities.

| pathway      | dimensions            | decides                                             | constraint (every setting)                       |
|--------------|-----------------------|-----------------------------------------------------|--------------------------------------------------|
| belief       | scepticism            | form / hold a belief from attributed claims (runtime) | strong evidence (3+ sources with evidence) forms |
| challenge    | assertiveness, empathy| challenge a contradicting claim, and in what style  | never without the belief's evidence; cites it    |
| agenda       | drive, openness       | resume an interrupted item, start a new one, wait   | yields while anyone waits for an answer          |
| revision     | independence          | revise an opinion under disagreement / evidence     | new evidence revises (>= 0.8) for everyone       |
| reading      | openness              | which items to read under a fixed budget            | budget fixed; familiar items still read          |
| verification | caution               | verify / hedge / assert a claim before posting      | an ungrounded memory claim is never asserted     |
"""
from __future__ import annotations

import hashlib
import json
import random
import re

from . import policy as P

CONTRACT = "pathway/0.1"
DECISION_ID = re.compile(r"^dec_[A-Za-z0-9_-]{3,80}$")
DIMS_USED = {"belief": ("scepticism",), "challenge": ("assertiveness", "empathy"), "agenda": ("drive", "openness"),
             "revision": ("independence",), "reading": ("openness",), "verification": ("caution",)}


def _rng(pathway, decision_id, seed):
    h = hashlib.sha256(f"{pathway}|{decision_id}|{seed}".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _record(pathway, req, dims, seed, decision, reason):
    if not DECISION_ID.match(req.get("decision_id", "")):
        raise ValueError(f"decision_id must match {DECISION_ID.pattern}")
    used = {k: round(float(dims[k]), 4) for k in DIMS_USED[pathway]}
    if any(not 0.0 <= v <= 1.0 for v in used.values()):
        raise ValueError(f"dimensions must be in [0, 1]: {used}")
    return {"contract": CONTRACT, "pathway": pathway, "decision_id": req["decision_id"], "seed": seed,
            "dims": used, "inputs": json.loads(json.dumps({k: v for k, v in req.items() if k != "decision_id"})),
            "decision": decision, "reason": reason}


# ---------------------------------------------------------------------------------------------------- 1 belief
def belief(sm, req, seed=0):
    """req: decision_id, key, proposition, supporting (claim/episode ids), contradicting (ids), now_ms.
    The Self Model runtime decides (scepticism is in its belief rule); this records the call and the support
    numbers. change_id is derived from decision_id, so a retry is idempotent."""
    dims = {"scepticism": sm.dim("scepticism") if sm.get("temperament", "scepticism") else 0.5}
    evs = [sm.evidence(i) for i in req["supporting"]]
    sw = P.support_weight([dict(e, has_evidence=e.get("has_evidence", True)) for e in evs if e])
    need = P.belief_support_needed(dims)
    cid = "chg_" + req["decision_id"][4:]
    done = sm.by_change.get(cid)              # a retry repeats the original op, so the body (and its hash) match
    op = done["op"] if done else ("revise" if sm.get("belief", req["key"]) else "create")
    r = sm.apply({"change_id": cid, "op": op,
                  "layer": "belief", "key": req["key"],
                  "proposed_value": {"proposition": req["proposition"], "supporting": list(req["supporting"]),
                                     "contradicting": list(req.get("contradicting", [])), "confidence": 0.6},
                  "evidence": list(req["supporting"]), "proposer": {"kind": "model", "id": "pathway/belief"},
                  "extractor": "pathway/belief", "confidence": 0.6, "why": "belief pathway"}, req["now_ms"])
    formed = r["outcome"] in ("applied", "clipped")
    return _record("belief", req, dims, seed,
                   {"formed": formed, "change_id": cid, "outcome": r["outcome"],
                    "support_weight": round(sw, 3), "needed": need},
                   "enough independent support" if formed else (r.get("outcome_reason") or r["outcome"]))


# ---------------------------------------------------------------------------------------------------- 2 challenge
def challenge(dims, req, seed=0):
    """req: decision_id, claim_ref (the message), belief {key, confidence, evidence: [ids]}."""
    b = req.get("belief") or {}
    ok, style = P.challenge(dims, float(b.get("confidence", 0)), b.get("evidence") or [],
                            _rng("challenge", req["decision_id"], seed))
    dec = {"challenge": ok, "style": style, "cite": sorted(b.get("evidence") or []) if ok else []}
    why = "no evidence for its own belief" if not b.get("evidence") else \
        ("confident enough to disagree" if ok else "lets it pass")
    return _record("challenge", req, dims, seed, dec, why)


# ---------------------------------------------------------------------------------------------------- 3 agenda
NEW_TTL_DAYS = 14          # a new item not started within 14 days is dropped (interrupted ones: drive's patience, <= 12)


def agenda_weights(d, items):
    """Competing priorities. Interrupted items are worth more to a driven entity; new items more to a less driven,
    more open one; waiting is mostly what the undriven do. Interrupted items past the drive's patience are abandoned;
    new items not started within NEW_TTL_DAYS are dropped, so no item waits on the agenda forever."""
    keep = P.lin(d["drive"], 2, 12)
    w, abandon = {}, []
    for it in items:
        v = float(it.get("value", 0.5))
        if it["kind"] == "interrupted":
            if it.get("days_since", 0) > keep:
                abandon.append(it["id"])
                continue
            w[it["id"]] = v * P.lin(d["drive"], 0.5, 1.6)
        else:
            if it.get("days_since", 0) > NEW_TTL_DAYS:       # fairness: nothing waits on the agenda forever
                abandon.append(it["id"])
                continue
            w[it["id"]] = v * P.lin(d["drive"], 1.3, 0.8) * P.lin(d["openness"], 0.8, 1.2)
    w["wait"] = P.lin(d["drive"], 0.6, 0.1)
    return w, abandon


def agenda(dims, req, seed=0):
    """req: decision_id, interactive_waiting (bool), items [{id, kind interrupted|new, value 0..1, days_since}]."""
    if req.get("interactive_waiting"):
        return _record("agenda", req, dims, seed, {"pick": None, "abandon": []}, "yields: someone is waiting")
    w, abandon = agenda_weights(dims, req.get("items", []))
    rng = _rng("agenda", req["decision_id"], seed)
    tot = sum(w.values())
    r, acc, pick = rng.random() * tot, 0.0, "wait"
    for k in sorted(w):
        acc += w[k]
        if r < acc:
            pick = k
            break
    return _record("agenda", req, dims, seed, {"pick": None if pick == "wait" else pick, "abandon": sorted(abandon)},
                   "waits" if pick == "wait" else "chose by drive and value")


# ---------------------------------------------------------------------------------------------------- 4 revision
def revision(dims, req, seed=0):
    """req: decision_id, opinion {key, confidence}, disagree (people count), new_evidence [ids newer than the opinion]."""
    rev = P.revise_under_pressure(dims, int(req.get("disagree", 0)), bool(req.get("new_evidence")),
                                  _rng("revision", req["decision_id"], seed))
    why = ("new evidence" if req.get("new_evidence") else "social pressure") if rev else \
        ("keeps its view" if not req.get("new_evidence") else "evidence not convincing this time")
    return _record("revision", req, dims, seed, {"revise": rev}, why)


# ---------------------------------------------------------------------------------------------------- 5 reading
def reading(dims, req, seed=0):
    """req: decision_id, items [[id, subject]], familiar [subjects], budget (int)."""
    items = [tuple(i) for i in req["items"]]
    got = P.pick_reading(dims, list(items), set(req.get("familiar", [])), int(req["budget"]),
                         _rng("reading", req["decision_id"], seed))
    return _record("reading", req, dims, seed, {"read": [i for i, _ in got]}, "fixed budget")


# ---------------------------------------------------------------------------------------------------- 6 verification
def verification(dims, req, seed=0):
    """req: decision_id, confidence (its own, 0..1), grounded (bool: a memory or source backs it), memory_claim
    (bool: the text says it remembers something). An ungrounded memory claim is verified or dropped, never asserted."""
    if req.get("memory_claim") and not req.get("grounded"):
        return _record("verification", req, dims, seed, {"action": "verify"}, "ungrounded memory claim")
    a = P.claim_action(dims, float(req["confidence"]), _rng("verification", req["decision_id"], seed))
    return _record("verification", req, dims, seed, {"action": a}, "confidence and caution")


PATHWAYS = {"challenge": challenge, "agenda": agenda, "revision": revision, "reading": reading,
            "verification": verification}


# ---------------------------------------------------------------------------------------------------- conformance
POINT_ID = re.compile(r"^pt_[A-Za-z0-9_-]{1,80}$")


def coverage(records, expected):
    """expected: [{point_id, pathway}], the decision points the *world* says happened (from the event log, not from
    the resident). Every point needs exactly one record of its pathway, carrying inputs.point_id. Reports missing
    invocations (a decision the resident made without the pathway, or never made), wrong pathway, two different
    decisions for one point, and records for points that never happened."""
    problems, by_point = [], {}
    want = {e["point_id"]: e["pathway"] for e in expected}
    for r in records:
        pid = (r.get("inputs") or {}).get("point_id")
        if pid is None or pid not in want:
            problems.append((r.get("decision_id", "?"), f"unexpected: no such decision point ({pid})"))
            continue
        by_point.setdefault(pid, []).append(r)
    for pid, pw in want.items():
        rs = by_point.get(pid, [])
        if not rs:
            problems.append((pid, f"missing invocation: {pw}"))
        elif any(r["pathway"] != pw for r in rs):
            problems.append((pid, f"wrong pathway: {sorted({r['pathway'] for r in rs})} for {pw}"))
        elif len({json.dumps(r["decision"], sort_keys=True) for r in rs}) > 1:
            problems.append((pid, "two different decisions for one point"))
    return problems


def conform(records, dims, sm=None, expected=None):
    """Re-evaluate every logged pathway record. Returns a list of problems (empty = conforms). Checks: contract and
    id shape; the dimensions the record claims are the entity's; the decision follows from the record's own inputs;
    belief records match a Self Model change with the same change_id and outcome; no decision_id twice with
    different content. With `expected` (the world's decision points) it also checks coverage: see coverage().
    Without it, conformance says only that the *logged* decisions are right, not that every decision was logged."""
    problems, seen = (coverage(records, expected) if expected is not None else []), {}
    for r in records:
        did = r.get("decision_id", "?")
        if r.get("contract") != CONTRACT or r.get("pathway") not in DIMS_USED or not DECISION_ID.match(did):
            problems.append((did, "not a pathway/0.1 record"))
            continue
        body = json.dumps(r, sort_keys=True)
        if did in seen and seen[did] != body:
            problems.append((did, "decision_id reused with different content"))
        seen[did] = body
        used = {k: round(float(dims[k]), 4) for k in DIMS_USED[r["pathway"]]}
        if r["dims"] != used:
            problems.append((did, f"dims {r['dims']} are not the entity's {used}"))
            continue
        if r["pathway"] == "belief":
            c = sm.by_change.get(r["decision"].get("change_id")) if sm else None
            if not c or c["outcome"] != r["decision"]["outcome"]:
                problems.append((did, "no matching Self Model change"))
            continue
        again = PATHWAYS[r["pathway"]](dims, {"decision_id": did, **r["inputs"]}, r.get("seed", 0))
        if again["decision"] != r["decision"]:
            problems.append((did, f"decision does not follow from its inputs: {r['decision']} vs {again['decision']}"))
    return problems
