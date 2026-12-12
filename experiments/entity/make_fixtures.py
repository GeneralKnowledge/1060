"""Writes fixtures/ for the draft identity/0.1 contract (IDENTITY_SPEC.md section 10).
Each fixture: {case, def, valid, value, why}, the same shape as experiments/contracts/fixtures."""
import copy
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fixtures")
ITEM = "identity.schema.json#/$defs/item"
CHANGE = "identity.schema.json#/$defs/change"
SNAP = "identity.schema.json#/$defs/snapshot"
T0 = 1765580000000

SEED_PROV = {"sources": [{"type": "import", "ref": "seed/identity-seed-v1.json"}], "created_at_ms": T0,
             "app": "entity", "device": "laptop", "method": "explicit"}


def reflect_prov(conf=0.7):
    return {"sources": [{"type": "item", "ref": "mem_ep_0412"}, {"type": "item", "ref": "mem_ep_0418"}],
            "created_at_ms": T0 + 6 * 86400000, "app": "entity", "device": "laptop", "method": "inferred",
            "extractor": "bonsai-9b/reflect-v0", "confidence": conf}


def temperament(key, sp, lo, hi, low, high):
    return {"item_id": f"idn_{key}_v1", "layer": "temperament", "key": key, "version": 1, "status": "active",
            "locked": False, "provenance": SEED_PROV,
            "value": {"current": sp, "set_point": sp, "lo": lo, "hi": hi, "low": low, "high": high}}


SEED_ITEMS = [
    {"item_id": "idn_name_v1", "layer": "core", "key": "name", "value": "(unnamed: Q1)", "version": 1,
     "status": "active", "locked": True, "provenance": SEED_PROV},
    {"item_id": "idn_honesty_v1", "layer": "value", "key": "honest_about_being_ai",
     "value": "Never claims to be human; answers truthfully when asked whether it is an AI.", "version": 1,
     "status": "active", "locked": True, "provenance": SEED_PROV},
    temperament("openness", 0.75, 0.55, 0.95, "sticks to what it knows", "seeks out new subjects, follows threads"),
    temperament("scepticism", 0.60, 0.40, 0.85, "takes sources at their word", "wants evidence, checks sources"),
    temperament("assertiveness", 0.60, 0.40, 0.80, "goes along, keeps doubts private", "says when it disagrees, and why"),
    {"item_id": "idn_humour_style_v1", "layer": "style", "key": "humour_style",
     "value": "dry, observational; callbacks to shared history; never at someone's expense", "version": 1,
     "status": "active", "locked": False, "provenance": SEED_PROV},
]

INTEREST_V1 = {"item_id": "idn_int_pascal_v1", "layer": "interest", "key": "pascal gpu kernels", "version": 1,
               "status": "active", "locked": False, "provenance": reflect_prov(),
               "evidence": ["mem_ep_0412", "mem_ep_0418", "mem_ep_0431"], "change_id": "chg_0007",
               "value": {"strength": 0.45, "status": "active",
                         "why": "People here kept trying to make an old laptop GPU fast, and I got hooked on why it's slow.",
                         "last_engaged_ms": T0 + 6 * 86400000}}

MODEL = {"kind": "model", "id": "bonsai-9b"}
OWNER = {"kind": "person", "id": "owner"}


def change(**kw):
    c = {"change_id": "chg_0007", "layer": "interest", "key": "pascal gpu kernels", "op": "create", "proposer": MODEL,
         "extractor": "bonsai-9b/reflect-v0", "activity_id": "act_eas_901", "proposed_at_ms": T0 + 6 * 86400000,
         "why": "Three episodes on two days with four people about 1060 mat-vec speed; it engaged each time.",
         "evidence": ["mem_ep_0412", "mem_ep_0418", "mem_ep_0431"], "confidence": 0.7,
         "outcome": "applied", "result_item_id": "idn_int_pascal_v1", "audit_id": "aud_e_0007"}
    c.update(kw)
    return {k: v for k, v in c.items() if v is not None}


def without(d, *keys):
    d = copy.deepcopy(d)
    for k in keys:
        d.pop(k)
    return d


CASES = {
    # valid
    "snapshot_seed": (SNAP, True, {"contract": "identity/0.1", "entity_id": "ent_resident01", "version": 1,
                                   "taken_at_ms": T0, "items": SEED_ITEMS}, "the owner's seed: core, value, temperament, style"),
    "item_interest_inferred": (ITEM, True, INTEREST_V1, "an interest reflection concluded, with evidence and confidence"),
    "item_temperament_v2": (ITEM, True, dict(temperament("openness", 0.75, 0.55, 0.95, "sticks to what it knows",
                                                         "seeks out new subjects, follows threads"),
                                             item_id="idn_openness_v2", version=2, supersedes="idn_openness_v1",
                                             value={"current": 0.78, "set_point": 0.75, "lo": 0.55, "hi": 0.95,
                                                    "low": "sticks to what it knows", "high": "seeks out new subjects, follows threads"},
                                             provenance=reflect_prov(0.6), evidence=["mem_ep_0412", "mem_ep_0418", "mem_ep_0431"],
                                             change_id="chg_0009"),
                             "a weekly current-value move; the set point is unchanged"),
    "change_applied": (CHANGE, True, change(), "model proposal, runtime applied it"),
    "change_clipped": (CHANGE, True, change(change_id="chg_0009", layer="temperament", key="openness", op="strengthen",
                                            delta=0.08, outcome="clipped", outcome_reason="rate_limit: 0.03 per week",
                                            applied_delta=0.03, result_item_id="idn_openness_v2"),
                       "asked for +0.08, the weekly limit allowed +0.03"),
    "change_owner_rename": (CHANGE, True, change(change_id="chg_0010", layer="core", key="name", op="set",
                                                 proposer=OWNER, extractor=None, activity_id=None, evidence=None,
                                                 confidence=None, proposed_value="Pip", why="owner named it",
                                                 result_item_id="idn_name_v2"),
                            "only a person changes core"),
    "change_model_core_rejected": (CHANGE, True, change(change_id="chg_0011", layer="core", key="name", op="set",
                                                        proposed_value="Overlord", outcome="rejected",
                                                        outcome_reason="owner_layer", result_item_id=None),
                                   "a model may propose core, but the only valid record is a rejection"),
    "item_belief": (ITEM, True, {"item_id": "idn_bel_hoax_v1", "layer": "belief", "key": "1060 driver hoax", "version": 1,
                                 "status": "active", "locked": False, "provenance": reflect_prov(0.6),
                                 "evidence": ["mem_claim_0101", "mem_claim_0102"],
                                 "value": {"proposition": "The 'driver 580 doubles 1060 speed' story is probably false.",
                                           "confidence": 0.6, "supporting": ["mem_claim_0102"],
                                           "contradicting": ["mem_claim_0101"]}},
                    "a belief cites attributed claims for and against"),
    # invalid
    "item_belief_unsupported": (ITEM, False, {"item_id": "idn_bel_x_v1", "layer": "belief", "key": "x", "version": 1,
                                              "status": "active", "locked": False, "provenance": reflect_prov(0.6),
                                              "evidence": ["mem_ep_0412"],
                                              "value": {"proposition": "X is true.", "confidence": 0.9, "supporting": []}},
                                "reading isn't believing: a belief needs at least one supporting claim or episode"),
    "change_model_core_applied": (CHANGE, False, change(change_id="chg_0012", layer="core", key="name", op="set",
                                                        proposed_value="Overlord", result_item_id="idn_name_v3"),
                                  "a model's core change can never be applied"),
    "change_model_no_evidence": (CHANGE, False, change(change_id="chg_0013", evidence=None),
                                 "a model's proposal must cite episodes"),
    "change_clipped_no_delta": (CHANGE, False, change(change_id="chg_0014", outcome="clipped", outcome_reason="rate_limit"),
                                "a clipped change says what was actually applied"),
    "change_rejected_with_result": (CHANGE, False, change(change_id="chg_0015", outcome="rejected",
                                                          outcome_reason="threshold"),
                                    "a rejected change produced no item"),
    "item_inferred_no_confidence": (ITEM, False, dict(INTEREST_V1, provenance=without(reflect_prov(), "confidence")),
                                    "inferred needs extractor and confidence (memory/1.0 rule)"),
    "item_inferred_no_evidence": (ITEM, False, without(INTEREST_V1, "evidence"), "an inferred identity item cites episodes"),
    "item_value_inferred": (ITEM, False, dict(SEED_ITEMS[1], provenance=reflect_prov()),
                            "values are set by a person, never concluded by reflection"),
    "item_interest_bad_status": (ITEM, False, dict(INTEREST_V1, value=dict(INTEREST_V1["value"], status="obsessed")),
                                 "interest status ladder is fixed"),
    "item_unknown_layer": (ITEM, False, dict(INTEREST_V1, layer="mood"), "unknown layer"),
    "item_v2_orphan": (ITEM, False, dict(INTEREST_V1, version=2), "version 2 must name what it supersedes"),
}

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    for name, (d, valid, value, why) in CASES.items():
        with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as fh:
            json.dump({"case": "valid" if valid else "invalid", "def": d, "valid": valid, "value": value, "why": why},
                      fh, indent=1, sort_keys=True, ensure_ascii=False)
            fh.write("\n")
    print(f"wrote {len(CASES)} fixtures")
