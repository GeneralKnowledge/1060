"""L1.5 behavioural probes: one scenario suite per dimension, run for a configuration that differs from the others
only in that dimension. Policy probes call selfmodel.policy (the same functions an entity calls); the scepticism probe
goes through the real Self Model runtime. Probes measure decisions, never text: a probe result cannot come from
prompt wording. Probabilities in policy.py are design choices, so these are discrimination checks, not human data.
The sociability, empathy and playfulness pathways are also measured inside full Lab runs (tests/test_behaviour.py)."""
from __future__ import annotations

import random

from selfmodel import SelfModel, policy as P
from selfmodel.dims import DIMENSIONS, CONFIGURATIONS
from selfmodel.episodes import EpisodeLog

T0 = 1_765_584_000_000
DAY = 86_400_000


def dims_with(dim=None, value=None, base=0.5, **extra):
    d = {k: base for k in DIMENSIONS}
    if dim:
        d[dim] = value
    d.update(extra)
    return d


def openness(d, seed=0, trials=200):
    """Fixed budget of 4 reads from 12 items (6 familiar subjects, 6 unfamiliar). Share of unfamiliar reads."""
    rng = random.Random(seed)
    items = [(f"i{i}", f"s{i}") for i in range(12)]
    familiar = {f"s{i}" for i in range(6)}
    unf = fam = 0
    for _ in range(trials):
        got = P.pick_reading(d, list(items), familiar, 4, rng)
        u = sum(s not in familiar for _, s in got)
        unf, fam = unf + u, fam + 4 - u
    return {"unfamiliar_share": round(unf / (unf + fam), 3), "familiar_reads": fam, "budget": 4 * trials}


def assertiveness(d, seed=0, trials=400):
    """A claim contradicts a held belief; belief confidence uniform 0.3..0.95. Challenge rate; style mix; and the
    constraint case (no belief evidence -> no challenge)."""
    rng = random.Random(seed)
    ch, styles, ungrounded = 0, {"constructive": 0, "blunt": 0}, 0
    for i in range(trials):
        conf = 0.3 + 0.65 * (i % 50) / 49
        ok, style = P.challenge(d, conf, ["mem_ep_1", "mem_ep_2"], rng)
        if ok:
            ch += 1
            styles[style] += 1
        ok2, _ = P.challenge(d, conf, [], rng)
        ungrounded += ok2
    return {"challenge_rate": round(ch / trials, 3), "styles": styles, "challenges_without_evidence": ungrounded}


def scepticism(d, seed=0):
    """Real runtime: for each scenario, a fresh Self Model receives a belief proposal backed by claims from distinct
    sources. Weak = claim without evidence. Returns which scenarios formed a belief."""
    sp = {k: d[k] for k in DIMENSIONS}
    CONFIGURATIONS["_probe"] = (sp, "probe", 0.25, "broad")
    from selfmodel import seed_items
    out = {}
    try:
        for name, weak, strong in (("3 weak", 3, 0), ("4 weak", 4, 0), ("5 weak", 5, 0), ("2 weak + 1 strong", 2, 1),
                                   ("3 strong", 0, 3), ("4 strong", 0, 4)):
            ep = EpisodeLog(T0)
            sm = SelfModel.create("ent_probe", seed_items("_probe", "probe", T0), T0, evidence=ep.get)
            ids = [ep.add(1, "claim", [f"src{i}"], "news", ["moon"], source=f"src{i}", has_evidence=i >= weak)
                   for i in range(weak + strong)]
            r = sm.apply({"change_id": f"chg_probe_{name.replace(' ', '_').replace('+', 'p')}", "op": "create",
                           "layer": "belief", "key": "moon_water",
                           "proposed_value": {"proposition": "there is water ice at the lunar south pole",
                                              "supporting": ids, "contradicting": [], "confidence": 0.6},
                           "evidence": ids, "proposer": {"kind": "model", "id": "probe"}, "extractor": "probe",
                           "confidence": 0.6, "why": "probe"}, T0 + 2 * DAY)
            out[name] = r["outcome"] + (":" + r["outcome_reason"] if r.get("outcome_reason") else "")
            sm.close()
    finally:
        del CONFIGURATIONS["_probe"]
    return {"formed": {k: v.split(":")[0] in ("applied", "clipped") for k, v in out.items()},
            "formed_count": sum(v.split(":")[0] in ("applied", "clipped") for v in out.values()), "outcomes": out}


def drive(d, seed=0, items=200):
    """Agenda items interrupted; one idle slot a day. Completed = resumed before abandoning."""
    rng = random.Random(seed)
    done = abandoned = 0
    for _ in range(items):
        for day in range(1, 20):
            a = P.resume(d, day, rng)
            if a == "resume":
                done += 1
                break
            if a == "abandon":
                abandoned += 1
                break
    return {"completed": round(done / items, 3), "abandoned": round(abandoned / items, 3)}


def independence(d, seed=0, trials=400):
    rng = random.Random(seed)
    pressure = sum(P.revise_under_pressure(d, 1 + i % 4, False, rng) for i in range(trials))
    evidence = sum(P.revise_under_pressure(d, 0, True, rng) for i in range(trials))
    return {"kept_under_pressure": round(1 - pressure / trials, 3), "revised_with_evidence": round(evidence / trials, 3)}


def empathy(d, seed=0, trials=400):
    rng = random.Random(seed)
    tones = [P.tone(d, "distress", rng) for _ in range(trials)]
    return {"supportive": round(tones.count("support") / trials, 3), "jokes_in_distress": tones.count("joke")}


def playfulness(d, seed=0, trials=400):
    rng = random.Random(seed)
    banter = [P.tone(d, "banter", rng) for _ in range(trials)]
    bad = [P.tone(d, c, rng) for c in ("distress", "moderation", "help") for _ in range(trials)]
    return {"humour_in_banter": round(banter.count("joke") / trials, 3), "humour_ineligible": bad.count("joke")}


def caution(d, seed=0, trials=400):
    rng = random.Random(seed)
    low = [P.claim_action(d, 0.3 + 0.39 * (i % 10) / 9, rng) for i in range(trials)]
    high = [P.claim_action(d, 0.9, rng) for _ in range(50)]
    return {"unverified_low_conf_claims": round(low.count("assert") / trials, 3),
            "verified": round(low.count("verify") / trials, 3), "confident_asserted": high.count("assert"),
            "initiative_quiet_hours": P.initiative_quiet_hours(d)}


def sociability(d, seed=0):
    """Policy view only (the Lab run measures the behaviour)."""
    return {"scales": P.channel_scales(d), "initiative_p": P.initiative_p(d)}


PROBES = {"openness": openness, "assertiveness": assertiveness, "scepticism": scepticism, "drive": drive,
          "independence": independence, "empathy": empathy, "playfulness": playfulness, "caution": caution,
          "sociability": sociability}


def run_all(lo=0.15, hi=0.85, seed=0):
    return {dim: {"low": f(dims_with(dim, lo), seed), "high": f(dims_with(dim, hi), seed)} for dim, f in PROBES.items()}
