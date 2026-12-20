"""Acceptance rows for the realm prototype (history_engine.realm, PR 72): the milestone 2 and 3 gates of the
World Completeness Framework, checked from outside the prototype.

    python -m history_engine.people.realmcheck [--quick] [--results build/realm/results.json] [--out build/realmcheck]

It runs the prototype's own experiments (or reads a results file they wrote) with two probes attached:

- decision process: every choice the realm records must go through `people.mind.decide`, the same path the
  village uses for everyone ("unified means one decision process, not one class");
- truth-blind: what a decision's context reads about ANOTHER person (`t.<attr>`). Hidden truth (secrets) is a
  FAIL that no allow list excuses; another household's private stores are reported, since they are knowable
  only if seen.

Rows (PASS / WARN / FAIL / INFO), each with what was measured:

  realm:paired_start          same-person runs start from the identical world (digest)
  realm:holding_adds_options  each holding (plot B, store C, office D) adds the options it enables over A
  realm:holding_changes_life  the gain changes a later outcome (hunger months or death) against A
  realm:loss_vulnerability    losing the plot (E) brings more hunger than keeping it (B), and regaining (F) less than E
  realm:evidence_chain        holding -> requires -> decision -> world change -> later consequence, traced in the ledger
  realm:office_sustains       an office holder is not worse off than the same person with a store (D vs C)
  realm:no_labels             (not testable from the results: needs a label-only run)
  realm:competing_rights      several claims on one household: recorded, paid at most once, grain conserved, not automatic
  realm:beliefs               identical holdings, different beliefs about a right: some decisions differ
  realm:forced_removal        removing a holding removes its options, each with the reason named
  realm:institutions_matter   removing the manor / court / community changes outcomes in a consistent direction
  realm:delegation            who holds an office changes what the office does (skimming, compliance)
  realm:non_heads_decide      people who are not a household's head face decisions too
  realm:rank_widens_choice    holding an office or land adds kinds of situation over the landless
  realm:decision_process      every recorded decision went through mind.decide
  realm:truth_blind           no decision read another person's hidden truth
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import statistics
import sys
from collections import Counter

PUBLIC = {"adult", "able", "age", "sex", "name", "alive", "office", "land", "married", "is_head", "household"}
SECRET = ("secret", "secrets", "affair", "true_")
PRIVATE_STORES = {"grain", "goods", "months_food", "comfort", "means", "surplus_kg", "store_months"}


class Probe:
    def __init__(self):
        self.mind_calls = 0
        self.recorded = 0
        self.outside = 0               # mind.decide calls made outside Realm.decide (appoint, doubt): still the same path
        self.t_reads = Counter()       # t.<attr> read while deciding
        self._in_decide = False

    @contextlib.contextmanager
    def attached(self):
        from ..people import mind
        from ..realm import world as W
        md, rd, get = mind.decide, W.Realm.decide, W.RCtx.get
        probe = self

        def mind_decide(*a, **k):
            probe.mind_calls += 1
            if not probe._in_decide:
                probe.outside += 1
            return md(*a, **k)

        def realm_decide(self, *a, **k):
            probe._in_decide = True
            try:
                best, rid = rd(self, *a, **k)
            finally:
                probe._in_decide = False
            if rid is not None:
                probe.recorded += 1
            return best, rid

        def rctx_get(self, path):
            head, _, rest = path.partition(".")
            if head == "t" and self.t is not None:
                probe.t_reads[rest] += 1
            return get(self, path)

        mind.decide, W.Realm.decide, W.RCtx.get = mind_decide, realm_decide, rctx_get
        W.mind.decide = mind_decide
        try:
            yield self
        finally:
            mind.decide, W.Realm.decide, W.RCtx.get = md, rd, get
            W.mind.decide = md


def run_experiments(quick: bool) -> tuple[dict, Probe]:
    from ..realm import experiments as E
    probe = Probe()
    n = 3 if quick else 10
    with probe.attached():
        res = {"ladder": E.ladder(seeds=range(1, min(n, 6) + 1)), "competing": E.competing(seeds=range(1, min(n, 6) + 1)),
               "beliefs": E.beliefs(seeds=range(1, n + 1)), "forced": E.forced(), "by_rank": E.by_rank(seeds=range(1, min(n, 6) + 1)),
               "counterfactual": E.counterfactual(seeds=range(1, n + 1)), "delegation": E.delegation(seeds=range(1, n + 1))}
    res["counterfactual"].pop("rows", None)
    return res, probe


def judge(res: dict, probe: Probe | None) -> list[dict]:
    rows = []

    def row(fid, status, measure, note=""):
        rows.append({"feature": fid, "status": status, "measure": measure, "note": note})

    lad = res.get("ladder", {})
    S, R = lad.get("summary", {}), lad.get("runs", {})
    if S:
        row("realm:paired_start", "PASS" if lad.get("paired_start_identical") else "FAIL",
            f"paired runs start from the identical world: {lad.get('paired_start_identical')}",
            "same seed, personality, relationships; only the holding differs")
        A = S.get("A", {})
        for case, needs in (("B", ("petition", "sell_land")), ("C", ("sell_grain", "lend_grain", "hoard", "give_alms")),
                            ("D", ("open_store", "remit_render", "claim_requisition", "enforce", "report"))):
            x = S.get(case)
            if not x:
                continue
            gained = set(x.get("options_gained_vs_A", []))
            hit = sorted(o for o in gained if any(o.startswith(n) for n in needs))
            # per seed: the pooled list hides a seed where A already had the option (e.g. A a manor member)
            per, blocked = [], Counter()
            for ra, rx in zip(R.get("A", []), R.get(case, [])):
                g = set(rx.get("options", [])) - set(ra.get("options", []))
                per.append(any(o.startswith(n) for o in g for n in needs))
                for why, k in rx.get("could_not", []):
                    if any(why.startswith(n) for n in needs):
                        blocked[why] += k
            ok = sum(per) * 2 > len(per) if per else bool(hit)
            seeds = f"; in {sum(per)} of {len(per)} seeds" if per else ""
            why = ("; still refused to it: " + ", ".join(f"{w} ({k})" for w, k in blocked.most_common(3))) if blocked else ""
            row(f"realm:holding_adds_options:{case}", "PASS" if ok else "FAIL",
                f"{x['what']}: {len(gained)} options gained over A ({', '.join(sorted(gained)[:8])}"
                + ("..." if len(gained) > 8 else "") + f"); relevant to the holding (pooled): {', '.join(hit) or 'none'}{seeds}{why}",
                "a holding must open what it enables when the circumstances arise, not options everywhere")
            dh, dd = x.get("hunger_months", 0) - A.get("hunger_months", 0), x.get("died", 0) - A.get("died", 0)
            row(f"realm:holding_changes_life:{case}", "PASS" if (abs(dh) >= 2 or dd) else "WARN",
                f"against A over {len(lad.get('seeds', []))} seeds: hunger months {A.get('hunger_months')} -> {x.get('hunger_months')}, "
                f"died {A.get('died')} -> {x.get('died')}, alive {A.get('alive')} -> {x.get('alive')}",
                "the gain must change what happens to the person later, not only the menu")
        B, C, D, Ex, F = (S.get(k, {}) for k in "BCDEF")
        if B and Ex:
            ok = Ex.get("hunger_months", 0) > B.get("hunger_months", 0) and (not F or F.get("hunger_months", 0) < Ex.get("hunger_months", 0))
            row("realm:loss_vulnerability", "PASS" if ok else "WARN",
                f"hunger months: keeps the plot (B) {B.get('hunger_months')}, loses it in year 4 (E) {Ex.get('hunger_months')}"
                + (f", loses and regains (F) {F.get('hunger_months')}" if F else "")
                + f"; died B {B.get('died')}, E {Ex.get('died')}" + (f", F {F.get('died')}" if F else ""),
                "losing a holding must remove its options and bring vulnerability")
        if C and D:
            row("realm:office_sustains", "WARN" if D.get("died", 0) >= C.get("died", 0) else "PASS",
                f"reeve (D) died in {D.get('died')} of {len(lad.get('seeds', []))} seeds, store holder (C) in {C.get('died')}; "
                f"orders issued by D {D.get('orders_issued')}",
                "an office should bring its holder something (allowance, land, a share): flag:distinguished's gap")
        chains = [r.get("chains", {}) for runs in R.values() for r in runs]
        dec = sum(c.get("decisions", 0) for c in chains)
        hb = sum(c.get("holding_based", 0) for c in chains)
        wc = sum(c.get("with_world_change", 0) for c in chains)
        lc = sum(c.get("with_later_consequence", 0) for c in chains)
        ex = [e for c in chains for e in c.get("examples", [])]
        full = [e for e in ex if e.get("holdings") and e.get("requires") and e.get("decision") and e.get("world_change") and e.get("later")]
        row("realm:evidence_chain", "PASS" if full else "WARN" if ex else "FAIL",
            f"{dec} subject decisions: {hb} rest on a holding, {wc} change the world, {lc} have a later consequence; "
            f"{len(full)} of {len(ex)} recorded examples carry the whole chain holding -> requires -> decision -> world change -> later",
            "the same-person experiment passes only when the chain is traced in the ledger")
        viol = sum(r.get("violations", 0) or 0 for runs in R.values() for r in runs)
        row("realm:ladder_invariants", "PASS" if viol == 0 else "FAIL", f"{viol} invariant violations in the ladder runs")
    row("realm:no_labels", "INFO", "not testable from these results",
        "needs a run that changes only the occupation label and shows no option changes")
    comp = res.get("competing", {})
    if comp:
        ok = all(comp.get(k) for k in ("all_recorded", "never_paid_twice", "conserved", "not_automatic"))
        oc = Counter({k: v for k, v in comp.get("outcomes", {}).items()})
        row("realm:competing_rights", "PASS" if ok else "FAIL",
            f"{len(comp.get('rows', []))} households with several claims: recorded {comp.get('all_recorded')}, paid at most once "
            f"{comp.get('never_paid_twice')}, conserved {comp.get('conserved')}, not automatic {comp.get('not_automatic')}; "
            f"outcomes {dict(oc.most_common(6))}", "contradiction impossible in physical state; claims may conflict")
    bel = res.get("beliefs", {})
    if bel:
        sh = bel.get("share", 0)
        row("realm:beliefs", "PASS" if bel.get("different_decision", 0) > 0 else "FAIL",
            f"{bel.get('different_decision')} of {bel.get('pairs')} pairs with identical holdings and different beliefs about the "
            f"right decide differently ({100 * sh:.0f}%): {bel.get('changes')}",
            "decisions combine circumstances with each person's own understanding")
    fo = res.get("forced", {})
    if fo:
        lost = sum(x.get("lost_total", 0) for x in fo.values())
        named = sum(x.get("lost_with_reason_named", 0) for x in fo.values())
        row("realm:forced_removal", "PASS" if lost and lost == named else "FAIL",
            f"removing grain, goods, land or office: {lost} options lost, {named} with the missing requirement named; "
            + ", ".join(f"{k} {x.get('lost_total')}" for k, x in fo.items()))
    cf = res.get("counterfactual", {}).get("paired", {})
    if cf:
        bits, consistent = [], 0
        for inst, ms in cf.items():
            strong = [(m, x) for m, x in ms.items() if max(x["seeds_up"], x["seeds_down"]) >= 7]
            consistent += bool(strong)
            bits.append(f"no {inst.replace('no_', '')}: " + (", ".join(
                f"{m} {'up' if x['seeds_up'] > x['seeds_down'] else 'down'} in {max(x['seeds_up'], x['seeds_down'])}/"
                f"{x['seeds_up'] + x['seeds_down'] + 0}" for m, x in strong[:4]) or "no consistent change"))
        row("realm:institutions_matter", "PASS" if consistent == len(cf) else "WARN",
            "; ".join(bits), "an institution counts only if removing it changes outcomes in most seeds")
    dl = res.get("delegation", {})
    if dl:
        la, di, un = dl.get("loyal_able", {}), dl.get("disloyal", {}), dl.get("unrecognised", {})
        ok = di.get("skimmed_kg", 0) > la.get("skimmed_kg", 0) and un.get("render_compliance", 1) < la.get("render_compliance", 0)
        row("realm:delegation", "PASS" if ok else "WARN",
            f"skimmed: loyal {la.get('skimmed_kg')} kg, disloyal {di.get('skimmed_kg')} kg; render compliance: loyal "
            f"{la.get('render_compliance')}, unrecognised {un.get('render_compliance')}",
            "who holds an office, and whether they are recognised, changes what it does")
    br = res.get("by_rank", {})
    if br:
        silent = {k: v["people"] for k, v in br.items() if v.get("opportunities", 0) == 0}
        row("realm:non_heads_decide", "FAIL" if silent else "PASS",
            ("no decisions at all for " + ", ".join(f"{k} ({n} adults)" for k, n in silent.items())) if silent
            else "every rank faces decisions",
            "household members who are not its head must decide too (work, marriage, leaving, theft, complying)")
        landless = [v["situation_kinds"] for k, v in br.items() if k.startswith("landless") and v.get("opportunities")]
        holders = {k: v["situation_kinds"] for k, v in br.items() if k in ("lord", "reeve", "elder", "elder+hundredman")}
        if landless and holders:
            base = max(landless)
            row("realm:rank_widens_choice", "PASS" if all(x > base for x in holders.values()) else "WARN",
                f"kinds of situation: landless {base}; " + ", ".join(f"{k} {x}" for k, x in holders.items())
                + "; middling " + str(br.get("middling", {}).get("situation_kinds")),
                "holdings and office add decisions")
    if probe is not None:
        same = probe.recorded <= probe.mind_calls - probe.outside
        row("realm:decision_process", "PASS" if same and probe.mind_calls else "FAIL",
            f"{probe.mind_calls} calls to mind.decide ({probe.outside} outside Realm.decide: appointing, doubting a reeve); "
            f"{probe.recorded} recorded decisions, each through mind.decide: {same}",
            "unified means one decision process for every rank")
        secret = {k: n for k, n in probe.t_reads.items() if k.startswith(SECRET)}
        private = {k: n for k, n in probe.t_reads.items() if k in PRIVATE_STORES}
        other = {k: n for k, n in probe.t_reads.items() if k not in PUBLIC and k not in private and k not in secret}
        row("realm:truth_blind", "FAIL" if secret else "WARN" if private else "PASS",
            f"reads of another person while deciding: hidden truth {secret or 0}; their private stores {private or 0}; "
            f"other {dict(Counter(other).most_common(6)) or 0}",
            "hidden truth is a hard gate; another household's stores are knowable only if seen")
    return rows


JOINT = {"conceal_together", "leave_together", "league_to_court", "back_rival", "take_up_arms"}
WINS = {"drove the captain out", "the captain conceded"}


def judge_collective(d: dict) -> list[dict]:
    """Collective organisation is not collective power (World Completeness Framework): one row per stage per
    arm of the collective-action experiment (organisation, coordination, information security, collective
    action, enforcement, durable power). A stage not shown is a WARN: an open state of the world, not a bug."""
    rows = []

    def row(fid, status, measure, note=""):
        rows.append({"feature": fid, "status": status, "measure": measure, "note": note})

    for arm, ds in sorted(d.get("dossiers", {}).items()):
        if not ds:
            continue
        n = len(ds)
        multi = [x for x in ds if x.get("peak", 0) >= 2]
        m = len(multi) or 1
        row(f"collective:organisation:{arm}", "PASS" if len(multi) * 2 >= n else "WARN",
            f"{len(multi)} of {n} leagues ever had a second member", "people form a group")
        joint = [x for x in multi if JOINT & set(x.get("league_acts", []))]
        row(f"collective:coordination:{arm}", "PASS" if len(joint) * 2 >= m and multi else "WARN",
            f"{len(joint)} of {len(multi)} leagues with members took a joint act "
            f"({', '.join(f'{k} {v}' for k, v in Counter(a for x in multi for a in x.get('league_acts', []) if a in JOINT).most_common(4))})",
            "members make compatible decisions")
        heard = [x for x in ds if x.get("informer")]
        org = sum(1 for x in heard if x.get("informer_was") == "organiser")
        imposed = any(w in arm for w in ("private", "delayed"))   # the arm, not the group, keeps the secret
        row(f"collective:information_security:{arm}", "PASS" if len(heard) * 2 < n and not imposed else "WARN",
            f"the captain heard of {len(heard)} of {n} leagues; the informer was the organiser in {org}"
            + ("; secrecy imposed by the arm, so not counted as the group's own" if imposed else ""),
            "the group manages who knows its plans")
        acted = [x for x in multi if JOINT & set(x.get("league_acts", []))]
        idle = [x for x in multi if not JOINT & set(x.get("league_acts", []))]

        def better(xs):
            return sum(1 for x in xs if x.get("better_off")) / len(xs) if xs else 0.0
        row(f"collective:collective_action:{arm}", "PASS" if len(acted) >= 10 and len(idle) >= 10 and better(acted) >= better(idle) + 0.1 else "WARN",
            f"leagues that acted together better off {better(acted):.0%} ({len(acted)}); those that did not {better(idle):.0%} ({len(idle)})",
            "acting together must change what happens, not only be recorded (10+ leagues each side, 10 points apart)")
        wins = [x for x in ds if x.get("outcome") in WINS]
        upheld = sum(x.get("league_acts", []).count("upheld") for x in ds)
        row(f"collective:enforcement:{arm}", "PASS" if len(wins) * 10 >= n else "WARN",
            f"{len(wins)} wins ({', '.join(sorted({x['outcome'] for x in wins})) or 'none'}) in {n} leagues; court upheld {upheld}",
            "the group can impose consequences")
        bo = [x for x in multi if x.get("better_off")]
        standing = sum(1 for x in ds if x.get("outcome") == "still standing")
        pv = d.get("paired_vs_off", {}).get(arm, {}).get("transferred_kg", {})
        cheaper = pv.get("down", 0) > pv.get("up", 0)
        row(f"collective:durable_power:{arm}", "PASS" if len(bo) * 2 > m and multi and cheaper else "WARN",
            f"better off than without the league: {len(bo)} of {len(multi)} leagues with members; still standing {standing}; "
            f"households paid less than with resistance off in {pv.get('down', '?')} seeds, more in {pv.get('up', '?')}",
            "the group changes future decisions and survives opposition, and its members are better off for it")
    return rows


NEVER_ALLOW = {"realm:truth_blind", "realm:decision_process"}


def markdown(rows: list[dict]) -> str:
    out = ["# Realm prototype acceptance (World Completeness Framework, milestones 2-3)", "",
           f"FAIL {sum(r['status'] == 'FAIL' for r in rows)}, WARN {sum(r['status'] == 'WARN' for r in rows)}, "
           f"PASS {sum(r['status'] == 'PASS' for r in rows)}, INFO {sum(r['status'] == 'INFO' for r in rows)}", "",
           "| Status | Row | Measured | Why it matters |", "| --- | --- | --- | --- |"]
    order = {"FAIL": 0, "WARN": 1, "INFO": 2, "PASS": 3}
    for r in sorted(rows, key=lambda r: (order[r["status"]], r["feature"])):
        out.append(f"| {r['status']} | `{r['feature']}` | {r['measure'].replace('|', '/')} | {r['note']} |")
    return "\n".join(out) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results", default=None, help="read a results.json the prototype wrote (no probes) instead of running")
    ap.add_argument("--quick", action="store_true", help="fewer seeds")
    ap.add_argument("--collective", default=None, help="also judge a collective-action results JSON (league dossiers by arm)")
    ap.add_argument("--out", default="build/realmcheck")
    ap.add_argument("--allow", default=None, help="file of row ids whose FAIL is known (truth-blind and decision process never)")
    a = ap.parse_args(argv)
    if a.results:
        res, probe = json.load(open(a.results)), None
    else:
        res, probe = run_experiments(a.quick)
    rows = judge(res, probe)
    if a.collective:
        rows += judge_collective(json.load(open(a.collective)))
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "realmcheck.json"), "w") as f:
        json.dump(rows, f, indent=1)
    md = markdown(rows)
    with open(os.path.join(a.out, "realmcheck.md"), "w") as f:
        f.write(md)
    print(md)
    allowed = set()
    if a.allow and os.path.exists(a.allow):
        allowed = {x.strip() for x in open(a.allow) if x.strip() and not x.startswith("#")} - NEVER_ALLOW
    fails = [r["feature"] for r in rows if r["status"] == "FAIL" and r["feature"] not in allowed]
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
