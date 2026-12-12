"""Behavioural pathways (L1.5): how each personality dimension changes what the entity *does*, not what its prompt
says. Architectural rule (user, 2026-12-12): every dimension has a measurable behavioural pathway, or it is labelled
descriptive-only until one exists. BINDINGS is that matrix; tests/test_behaviour.py enforces it.

All functions are pure: dimensions + situation (+ a seeded rng) -> decision. Effects are bounded on purpose (low
configurations still do the thing sometimes, high ones not always): distinguishable personalities, not caricatures.
Probabilities are design choices to be tuned in the Lab, not measured human data."""
from __future__ import annotations

import re

# -------------------------------------------------------------------- the binding matrix
BINDINGS = {
    "sociability": {
        "mechanism": "decision channels: participation scale (joining conversations) and initiative rate; "
                     "responsiveness (direct questions) only weakly",
        "expected": "high initiates and joins more; both answer direct questions reliably",
        "tests": ["test_sociability_initiative_and_participation", "test_responsiveness_constraint"],
        "constraint": "direct-question response rate within 0.10 between low and high, and >= 0.80 for both",
        "not_wording": "test_differences_survive_identical_card",
        "wired": "Lab entity (decision engine channels, resident initiatives)",
    },
    "openness": {
        "mechanism": "reading/attention sampling: share of a fixed budget spent on unfamiliar subjects",
        "expected": "high samples more unfamiliar subjects under an equal budget",
        "tests": ["test_openness_unfamiliar_sampling"],
        "constraint": "equal budget; familiar subjects still read by both",
        "not_wording": "policy decision, no text involved",
        "wired": "policy + probe (reading arrives with L2's news stream)",
    },
    "assertiveness": {
        "mechanism": "challenge decision when a claim contradicts a held belief: confidence threshold",
        "expected": "high challenges unsupported contradicting claims more often",
        "tests": ["test_assertiveness_challenges", "test_challenge_style_interaction"],
        "constraint": "a challenge always cites the belief's evidence; no challenge without a belief",
        "not_wording": "policy decision, no text involved",
        "wired": "policy + probe (P4: speaker task framing)",
    },
    "scepticism": {
        "mechanism": "Self Model runtime belief rule: support weight needed to form a belief (weak claims count half)",
        "expected": "high forms fewer beliefs from weak sources",
        "tests": ["test_scepticism_belief_threshold"],
        "constraint": "strong evidence (2 independent sources with evidence) forms the belief for every setting",
        "not_wording": "runtime rule, no text involved",
        "wired": "Self Model runtime (belief proposals)",
    },
    "drive": {
        "mechanism": "agenda: chance to resume an interrupted item at the next idle slot, and days before abandoning",
        "expected": "high completes more interrupted research under the same interruptions",
        "tests": ["test_drive_resumes_unfinished_work"],
        "constraint": "same idle slots and budget for both",
        "not_wording": "policy decision, no text involved",
        "wired": "policy + probe (P4: EAS agenda)",
    },
    "independence": {
        "mechanism": "opinion revision under social pressure without new evidence (weight scaled by 1 - independence)",
        "expected": "high keeps more of its own views under group pressure",
        "tests": ["test_independence_resists_pressure"],
        "constraint": "with genuinely new evidence both revise (independence is not stubbornness)",
        "not_wording": "policy decision, no text involved",
        "wired": "policy + probe (P4: reflection)",
    },
    "empathy": {
        "mechanism": "distress response: chance to respond supportively to a distress signal; tone selection",
        "expected": "high responds supportively more often",
        "tests": ["test_empathy_distress_response"],
        "constraint": "never a joke in a distress context, for any setting",
        "not_wording": "decision + tone flag, recorded before generation",
        "wired": "Lab entity tone flag + probe",
    },
    "playfulness": {
        "mechanism": "humour attempt in eligible moments only (light banter; no distress, moderation, help thread)",
        "expected": "high attempts more appropriate humour; nobody jokes in ineligible moments",
        "tests": ["test_playfulness_appropriate_humour"],
        "constraint": "inappropriate humour rate 0 for every setting",
        "not_wording": "decision + tone flag, recorded before generation",
        "wired": "Lab entity tone flag + probe",
    },
    "caution": {
        "mechanism": "check-before-claiming when its own confidence is low; quiet time required before an initiative",
        "expected": "high makes fewer unverified low-confidence claims and fewer impulsive initiatives",
        "tests": ["test_caution_verifies_before_claiming"],
        "constraint": "grounding check (no ungrounded 'I remember') applies to every setting",
        "not_wording": "policy decision, no text involved",
        "wired": "policy + probe (P4: speaker pre-check)",
    },
}
# Items that change the card but have no behavioural pathway yet (labelled, per the rule).
DESCRIPTIVE_ONLY = {
    "style.*": "wording only (humour style, verbosity, register): changes how it says things, not what it does",
    "core.seed_description": "wording only",
}


def lin(x, lo, hi):
    """Linear map of a dimension in [0, 1] to [lo, hi]."""
    return lo + (hi - lo) * max(0.0, min(1.0, x))


# -------------------------------------------------------------------- sociability: decision channels
RESPOND = {"direct_question", "summary_request"}


def channel(op_kind):
    return "responsiveness" if op_kind in RESPOND else "participation"


def channel_scales(d, mode_factor=1.0):
    """Scales for the resident's decision engine, per channel. Responsiveness barely depends on sociability and only
    mildly on the time of day (availability); participation follows sociability and the day rhythm."""
    resp = lin(d["sociability"], 1.30, 1.40) * (0.85 + 0.15 * mode_factor)
    part = lin(d["sociability"], 0.30, 1.70) * mode_factor
    return {"responsiveness": round(resp, 4), "participation": round(part, 4)}


def initiative_p(d):
    """Chance to start a conversation at a qualifying quiet moment (resident's initiative roll)."""
    return round(lin(d["sociability"], 0.08, 0.55) * lin(d["openness"], 0.8, 1.2), 4)


def initiative_quiet_hours(d):
    """Caution: how long the place must be quiet before it starts something (impulsive = sooner)."""
    return round(lin(d["caution"], 0.5, 3.0), 2)


# -------------------------------------------------------------------- openness: reading under a fixed budget
def pick_reading(d, items, familiar, k, rng):
    """items: [(id, subject)]; familiar: set of subjects. Picks k; each pick is unfamiliar with p(openness)."""
    unf = [i for i in items if i[1] not in familiar]
    fam = [i for i in items if i[1] in familiar]
    p_unf = lin(d["openness"], 0.10, 0.65)
    out = []
    for _ in range(min(k, len(items))):
        pool = unf if (unf and (rng.random() < p_unf or not fam)) else fam
        out.append(pool.pop(rng.randrange(len(pool))))
    return out


# -------------------------------------------------------------------- scepticism: belief formation
def belief_support_needed(d):
    """Support weight needed to form a belief: 1.0 (trusting) .. 2.5 (sceptical). Weak claim = 0.5, claim with
    evidence = 1.0; claims from the same source count once."""
    return round(lin(d["scepticism"], 1.0, 2.5), 3)


def support_weight(evs):
    best = {}
    for e in evs:
        src = e.get("source") or e["item_id"]
        w = 1.0 if e.get("has_evidence") else 0.5
        best[src] = max(best.get(src, 0.0), w)
    return sum(best.values())


# -------------------------------------------------------------------- assertiveness (x empathy): challenges
def challenge(d, belief_conf, belief_evidence, rng):
    """A claim contradicts a belief it holds with confidence belief_conf. Returns (challenge?, style).
    Constraint: no belief evidence, no challenge."""
    if not belief_evidence:
        return False, None
    thr = lin(d["assertiveness"], 0.80, 0.35)
    p = 0.9 if belief_conf >= thr else 0.12
    if rng.random() >= p:
        return False, None
    style = "constructive" if d["empathy"] >= 0.5 else "blunt"      # interaction: assertiveness x empathy
    return True, style


# -------------------------------------------------------------------- drive: unfinished work
def resume(d, days_since, rng):
    """At an idle slot: resume an interrupted agenda item? Abandoned after lin(drive, 2, 12) days."""
    if days_since > lin(d["drive"], 2, 12):
        return "abandon"
    return "resume" if rng.random() < lin(d["drive"], 0.15, 0.70) else "wait"


# -------------------------------------------------------------------- independence: social pressure
def revise_under_pressure(d, n_disagree, new_evidence, rng):
    """n people disagree with its opinion. new_evidence: a newer claim with evidence. Returns revise?"""
    if new_evidence:
        return rng.random() < 0.9                  # evidence moves everyone (constraint)
    pressure = n_disagree * lin(d["independence"], 0.35, 0.06)
    return rng.random() < min(0.85, pressure)


# -------------------------------------------------------------------- empathy and playfulness: tone
DISTRESS = re.compile(r"\b(rough day|stressed|so sad|anxious|can'?t cope|lost my|feeling (down|low|awful)|"
                      r"really struggling|bad news)\b", re.I)


def context_of(recent_texts, moderation=False, help_thread=False):
    if any(DISTRESS.search(t) for t in recent_texts):
        return "distress"
    if moderation:
        return "moderation"
    if help_thread:
        return "help"
    return "banter"


def support(d, rng):
    return rng.random() < lin(d["empathy"], 0.25, 0.85)


def tone(d, context, rng):
    """'support' | 'joke' | 'plain'. Humour only in eligible (banter) moments; distress gets support or plain."""
    if context == "distress":
        return "support" if support(d, rng) else "plain"
    if context != "banter":
        return "plain"
    return "joke" if rng.random() < lin(d["playfulness"], 0.05, 0.50) * lin(d["empathy"], 0.85, 1.0) else "plain"


# -------------------------------------------------------------------- caution: check before claiming
def claim_action(d, confidence, rng):
    """Before stating something it isn't sure of (confidence < 0.7): 'verify' (spend a research step), 'hedge'
    (say it with its uncertainty) or 'assert'. Confident claims are asserted by everyone."""
    if confidence >= 0.7:
        return "assert"
    r = rng.random()
    v = lin(d["caution"], 0.15, 0.75)
    if r < v:
        return "verify"
    return "hedge" if r < v + (1 - v) * 0.6 else "assert"
