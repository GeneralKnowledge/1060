"""England and Wales enrichment: reconcile a local CK3 history set with the
independent record and measure what it would add.

Steps: (1) load the built world and the Wikidata people set into a knowledge
base; (2) add the CK3 titles, holders and families as game-derived statements;
(3) match CK3 characters to independent people; (4) derive a time-dependent,
many-to-many mapping from titles to polities; (5) report coverage, agreement,
conflicts and the dependencies that could be built.

Nothing here turns a game record into a historical one. A CK3 statement stays
`unknown` and `independent = False`; what changes is whether an independent
statement exists beside it.
"""

from __future__ import annotations

import difflib
import json
import unicodedata
from collections import Counter, defaultdict

from . import ck3
from .kb import KB, Source

ROOT_TITLES = ("k_england", "k_wales")
# Polities whose mapped territory lies in England or Wales during 1000-1499.
REGION = ("kingdom_of_england", "norman_england", "north_sea_empire", "denmark_england",
          "angevin_empire", "kingdom_of_gwynedd", "kingdom_of_powys", "kingdom_of_powys_wenwynwyn",
          "kingdom_of_powys_fadog", "kingdom_of_gwent", "kingdom_of_morgannwg", "kingdom_of_brycheiniog")
# Name-only links for realms with no independent ruler list (lowest confidence).
NAME_ONLY = {"k_england": ["north_sea_empire", "denmark_england", "angevin_empire"],
             "c_glamorgan": ["kingdom_of_morgannwg"], "c_monmouthshire": ["kingdom_of_gwent"],
             "c_brecknockshire": ["kingdom_of_brycheiniog"],
             "d_gwynedd": ["kingdom_of_gwynedd"],
             "d_powys": ["kingdom_of_powys", "kingdom_of_powys_wenwynwyn", "kingdom_of_powys_fadog"]}
ALIASES = [{"william", "guillaume", "wilhelm", "gwilym"}, {"henry", "henri"}, {"stephen", "etienne"},
           {"john", "jean", "ieuan"}, {"geoffrey", "geoffroy", "godfrey"}, {"matilda", "mathilde", "maud"},
           {"eleanor", "alienor"}, {"edward", "eadweard", "eadward"}, {"edmund", "eadmund"},
           {"ethelred", "aethelred", "aethelraed"}, {"cnut", "knud", "canute", "knut"},
           {"sweyn", "svend", "swein", "sven"}, {"harold", "harald"}, {"david", "dafydd"},
           {"gruffydd", "gruffudd", "griffith"}, {"llywelyn", "llewelyn"}, {"owain", "owen"},
           {"hugh", "hugues", "hugo"}, {"ralph", "raoul", "ranulf"}, {"walter", "gautier"},
           {"roger", "rogier"}, {"robert", "robrecht"}, {"richard", "ricard"}, {"philip", "philippe"},
           {"edgar", "eadgar"}, {"alfred", "aelfred"}, {"godwin", "godwine"}, {"hywel", "howell"},
           {"maredudd", "meredith"}, {"rhys", "rees"}, {"isabella", "isabel", "isabelle"},
           {"joan", "jeanne", "joanna"}, {"margaret", "marguerite"}, {"edith", "eadgyth"}]
_ALIAS = {n: i for i, group in enumerate(ALIASES) for n in group}


def norm(s: str) -> str:
    s = (s or "").lower().replace("æ", "ae").replace("ð", "d").replace("þ", "th").replace("ø", "o")
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if c.isalpha() or c == " ")


def name_match(ck3_name: str, wd_label: str) -> bool:
    a = norm(ck3_name).split()
    if not a:
        return False
    a = a[0]
    for tok in norm(wd_label).split():
        if tok == a or (_ALIAS.get(tok) is not None and _ALIAS.get(tok) == _ALIAS.get(a)):
            return True
        if len(a) >= 4 and len(tok) >= 4 and difflib.SequenceMatcher(None, a, tok).ratio() >= 0.8:
            return True
    return False


def reconcile_people(chars: dict, people: dict, wanted: set) -> dict:
    """ck3 id -> (qid, confidence, basis). Dates first, names second; a tie is no match."""
    by_death = defaultdict(list)
    for q, p in people.items():
        if p["death"]:
            by_death[p["death"][0]].append(q)
    out = {}

    def candidates(c):
        if not c or not c["death"]:
            return []
        found = []
        for dy in (c["death"][0] - 1, c["death"][0], c["death"][0] + 1):
            for q in by_death.get(dy, []):
                p = people[q]
                if not name_match(c["name"], p["name"]):
                    continue
                dd = abs(p["death"][0] - c["death"][0])
                known = bool(p["birth"] and c["birth"])
                bd = abs(p["birth"][0] - c["birth"][0]) if known else 3
                if bd > 5 or (not known and dd):
                    continue
                exact = tuple(p["death"]) == tuple(c["death"]) and p["dp"] >= 11
                score = 0.95 if exact else 0.85 if dd == 0 and bd <= 1 else 0.7 if bd <= 2 else 0.55
                found.append((score, q))
        return sorted(found, reverse=True)

    for cid in wanted:
        cand = candidates(chars.get(cid))
        if cand and (len(cand) == 1 or cand[0][0] > cand[1][0] or cand[0][1] == cand[1][1]):
            out[cid] = (cand[0][1], cand[0][0], "name and dates")
    # One pass through families: an unmatched parent of a matched child, where
    # the independent record names that child's parent and the names agree.
    for cid, (q, _, _) in list(out.items()):
        for role in ("father", "mother"):
            pc, pq = chars[cid].get(role), people[q].get(role)
            if pc and pq and pc in chars and pc not in out and pq in people and name_match(chars[pc]["name"], people[pq]["name"]):
                out[pc] = (pq, 0.75, f"{role} of a matched person, names agree")
    return out


def run(world: dict, people: dict, game: str, w0: int = 1000, w1: int = 1499) -> tuple[KB, dict]:
    kb = KB()
    kb.add_source(Source("cliopatria", "Cliopatria v0.2.2", "CC BY 4.0", True, "map_dataset"))
    kb.add_source(Source("wikidata", "Wikidata", "CC0", True, "reference_dataset"))
    kb.add_source(Source("ck3", "Crusader Kings III history files (local copy)",
                         "Paradox Interactive, all rights reserved", False, "game_files",
                         visibility="private"))
    kb.add_source(Source("derived", "History engine reconciliation", "ours", True, "derived"))

    # 1. Independent record -------------------------------------------------
    for pid in REGION:
        p = world["polities"].get(pid)
        if not p:
            continue
        kb.add_entity("clio:" + pid, "political_entity", p["name"], wikidata=p["qid"])
        for sp in p["spans"]:
            kb.say("clio:" + pid, "exists", "", "cliopatria", "verified",
                   valid_from=(sp[0]["from"], 0, 0), valid_to=(sp[-1]["to"], 0, 0))
        for r in p.get("reigns", []):
            kb.add_entity("wd:" + r["person"], "character", r["name"])
            kb.say("wd:" + r["person"], "ruler_of", "clio:" + pid, "wikidata", "verified",
                   valid_from=(r["from"], 0, 0), valid_to=(r["to"], 0, 0))
    refs = Counter()
    for q, p in people.items():
        refs["with a reference-work entry" if p["refs"] else "no reference-work entry"] += 1

    # 2. Game-derived record ------------------------------------------------
    tree = ck3.title_tree(game, ROOT_TITLES)
    hist = ck3.title_history(game, set(tree))
    chars = ck3.characters(game)
    spans = {t: [s for s in ck3.holder_spans(hist.get(t, []), w1) if s[1][0] >= w0 and s[0][0] <= w1]
             for t in tree}
    # A holder stays until the next entry; the files stop adding entries at
    # their last start date, so cut each tenure at the holder's own death.
    for t, ss in spans.items():
        cut = []
        for a, b, h in ss:
            death = chars.get(h, {}).get("death")
            if death and death < b:
                b = death
            if b > a and b[0] >= w0:
                cut.append((a, b, h))
        spans[t] = cut
    holders = {h for ss in spans.values() for _, _, h in ss}
    wanted = set(holders)
    for h in holders:
        c = chars.get(h)
        if c:
            wanted.update(x for x in (c["father"], c["mother"]) if x)
            wanted.update(s for _, s in c["spouses"])
    wanted &= set(chars)
    for t in tree:
        kb.add_entity("ck3:" + t, "title", t, tier=ck3.TIERS[t[0]], de_jure_parent=tree[t])

    def resolution(d):
        return "placeholder" if d and d[1:] == (1, 1) else "day"

    for cid in wanted:
        c = chars[cid]
        kb.add_entity("ck3:char:" + cid, "character", c["name"] or cid, dynasty=c["dynasty"])
        for role in ("father", "mother"):
            if c[role] in wanted:
                kb.say("ck3:char:" + c[role], "parent_of", "ck3:char:" + cid, "ck3", "unknown", data={"role": role})
        for d, s in c["spouses"]:
            if s in wanted:
                kb.say("ck3:char:" + cid, "spouse_of", "ck3:char:" + s, "ck3", "unknown", valid_from=d,
                       resolution=resolution(d))
    for t, ss in spans.items():
        for a, b, h in ss:
            kb.say("ck3:char:" + h, "holder_of", "ck3:" + t, "ck3", "unknown", valid_from=a, valid_to=b,
                   resolution=resolution(a))

    # 3. Identity -----------------------------------------------------------
    match = reconcile_people(chars, people, wanted)
    for cid, (q, conf, basis) in match.items():
        kb.add_entity("wd:" + q, "character", people[q]["name"], refs=people[q]["refs"])
        kb.link("ck3:char:" + cid, "wd:" + q, "derived",
                "high" if conf >= 0.85 else "medium" if conf >= 0.7 else "low", basis)

    # 4. Title -> polity, by year --------------------------------------------
    ruler_year = defaultdict(set)                       # (qid, year) -> polities
    known_ruler = defaultdict(set)                      # polity -> years with an independent ruler
    for pid in REGION:
        for r in world["polities"].get(pid, {}).get("reigns", []):
            for y in range(r["from"], r["to"] + 1):
                ruler_year[(r["person"], y)].add(pid)
                known_ruler[pid].add(y)
    exists = {pid: {y for sp in world["polities"][pid]["spans"] for y in range(sp[0]["from"], sp[-1]["to"] + 1)}
              for pid in REGION if pid in world["polities"]}
    holder_year = {t: {} for t in tree}                 # title -> year -> holder at year end
    for t, ss in spans.items():
        for a, b, h in ss:
            for y in range(max(a[0], w0), min(b[0], w1) + 1):
                if (y, 12, 31) >= a and (y, 12, 31) < b or y not in holder_year[t]:
                    holder_year[t][y] = h

    def realm_title(t, y):
        """Highest title in the chain of lieges that actually has a holder in year y."""
        chain, cur, seen = [t], t, {t}
        while True:
            up = ck3.liege_at(cur, y, hist, tree)
            if up is None or up in seen or up not in tree:
                break
            chain.append(up)
            seen.add(up)
            cur = up
        held = [x for x in chain if y in holder_year[x]]
        return held[-1] if held else None

    mapping = defaultdict(set)                          # (title, polity, basis) -> years
    for t in tree:
        for y in range(w0, w1 + 1):
            top = realm_title(t, y)
            if top is None:
                continue
            h = holder_year[top][y]
            q = match.get(h, (None,))[0]
            pols = [p for p in ruler_year.get((q, y), ()) if y in exists[p]] if q else []
            basis = "same ruler" if top == t else "liege chain to " + top
            if not pols and y in holder_year[t]:
                for cand in NAME_ONLY.get(t, []):
                    if y in exists.get(cand, ()):
                        pols, basis = [cand], "name only"
            if not pols:
                for cand in NAME_ONLY.get(top, []):
                    if y in exists.get(cand, ()):
                        pols, basis = [cand], ("name only" if top == t else "liege chain to " + top + " (name only)")
            for p in pols:
                mapping[(t, p, basis)].add(y)

    def runs(years):
        ys, out = sorted(years), []
        for y in ys:
            if out and y == out[-1][1] + 1:
                out[-1][1] = y
            else:
                out.append([y, y])
        return out

    for (t, p, basis), years in sorted(mapping.items()):
        for a, b in runs(years):
            kb.say("ck3:" + t, "same_realm_as" if "liege" not in basis else "part_of", "clio:" + p, "derived",
                   "inferred", valid_from=(a, 0, 0), valid_to=(b, 0, 0),
                   confidence="low" if "name only" in basis else "medium", note=basis)

    # 5. Measurements -------------------------------------------------------
    rep: dict = {"window": [w0, w1], "titles": dict(Counter(ck3.TIERS[t[0]] for t in tree)),
                 "independent_people": dict(refs)}
    recs = [(t, a, b, h) for t, ss in spans.items() for a, b, h in ss]
    rep["ck3_holder_records"] = len(recs)
    rep["ck3_distinct_holders"] = len(holders)
    cls = Counter()
    for t, a, b, h in recs:
        if h not in chars:
            cls["holder id not found in character files"] += 1
        elif h in match:
            cls["holder matched to an independent person"] += 1
        else:
            cls["holder not found in the independent set"] += 1
    rep["holder_records_by_support"] = dict(cls)
    rep["holder_records_with_placeholder_start_date"] = sum(1 for _, a, _, _ in recs if a[1:] == (1, 1))
    rep["distinct_holders_matched"] = len(holders & set(match))
    rep["match_confidence"] = dict(Counter("high" if c >= 0.85 else "medium" if c >= 0.7 else "low"
                                           for _, c, _ in match.values()))
    hc = [chars[h] for h in holders if h in chars]
    rep["holders_with_placeholder_birth"] = sum(1 for c in hc if c["birth"] and c["birth"][1:] == (1, 1))
    rep["holders_with_placeholder_death"] = sum(1 for c in hc if c["death"] and c["death"][1:] == (1, 1))
    rep["matched_holder_death_date_exact"] = sum(
        1 for h in holders & set(match)
        if chars[h]["death"] and people[match[h][0]]["death"] and people[match[h][0]]["dp"] >= 11
        and tuple(people[match[h][0]]["death"]) == tuple(chars[h]["death"]))
    rep["matched_holder_death_date_day_known_independently"] = sum(
        1 for h in holders & set(match) if people[match[h][0]]["death"] and people[match[h][0]]["dp"] >= 11)

    # crown: does the game agree with the independent ruler, year by year?
    agree = Counter()
    conflicts = []
    for y in range(w0, w1 + 1):
        h = holder_year["k_england"].get(y)
        ind = {q for (q, yy), ps in ruler_year.items() if yy == y and ps & {"kingdom_of_england", "norman_england"}}
        if not ind:
            agree["no independent ruler that year"] += 1
        elif h is None:
            agree["game has no holder"] += 1
        elif match.get(h, (None,))[0] in ind:
            agree["agree"] += 1
        else:
            agree["differ"] += 1
            conflicts.append([y, chars.get(h, {}).get("name"), sorted(people.get(q, {}).get("name", q) for q in ind)])
    rep["k_england_vs_independent_rulers_by_year"] = dict(agree)
    rep["k_england_conflict_years"] = conflicts[:12]

    # family links: where both records name a parent, do they agree?
    fam = Counter()
    for cid, (q, _, _) in match.items():
        for role in ("father", "mother"):
            pc, pq = chars[cid].get(role), people[q].get(role)
            if pc and pq:
                fam["agree" if match.get(pc, (None,))[0] == pq else
                    "differ" if pc in match else "game parent unmatched"] += 1
            elif pc:
                fam["only the game names a parent"] += 1
            elif pq:
                fam["only the independent record names a parent"] += 1
    rep["parent_links_for_matched_people"] = dict(fam)

    # ruler coverage in the region, before and after
    cov = {}
    tot = [0, 0, 0, 0]
    for pid, years in exists.items():
        years = {y for y in years if w0 <= y <= w1}
        before = years & known_ruler[pid]
        prop_m, prop_g = set(), set()
        for (t, p, basis), ys in mapping.items():
            if p != pid or "liege" in basis:
                continue
            for y in ys & years:
                (prop_m if holder_year[t].get(y) in match else prop_g).add(y)
        prop_m -= before
        prop_g -= before | prop_m
        cov[pid] = {"years": len(years), "independent_ruler": len(before),
                    "game_proposal_person_matched": len(prop_m), "game_proposal_only": len(prop_g)}
        for i, v in enumerate((len(years), len(before), len(prop_m), len(prop_g))):
            tot[i] += v
    rep["ruler_coverage_by_polity"] = cov
    rep["ruler_coverage_region"] = {"polity_years": tot[0], "independent": tot[1],
                                    "plus_game_proposals_person_matched": tot[2], "plus_game_only": tot[3]}

    # sub-realm titles: how many title-years can be placed in a polity
    placed = Counter()
    for (t, p, basis), ys in mapping.items():
        placed[("name only" if "name only" in basis else "ruler matched")] += len(ys)
    rep["title_years_total"] = len(tree) * (w1 - w0 + 1)
    rep["title_years_placed_in_a_polity"] = dict(placed)
    rep["title_to_polity_links"] = sum(len(runs(ys)) for ys in mapping.values())
    multi = defaultdict(set)
    for (t, p, _), ys in mapping.items():
        multi[t].add(p)
    rep["titles_mapped_to_more_than_one_polity_over_time"] = sum(1 for ps in multi.values() if len(ps) > 1)
    rep["example_c_middlesex"] = sorted([p, basis, runs(ys)] for (t, p, basis), ys in mapping.items() if t == "c_middlesex")

    # dependencies that could be built
    dep = Counter()
    for h in holders:
        c = chars.get(h)
        if not c:
            continue
        for role in ("father", "mother"):
            if c[role] in holders:
                dep["parent and child both title holders"] += 1
        dep["marriages of title holders"] += len(c["spouses"])
        dep["claims on titles in the region"] += sum(1 for _, t, _ in c["claims"] if t in tree)
        if c["killer"]:
            dep["deaths with a named killer"] += 1
    for c in chars.values():
        if c not in hc:
            dep["claims on region titles by outsiders"] += sum(1 for d, t, _ in c["claims"] if t in tree and w0 <= d[0] <= w1)
    liege_changes = sum(1 for t in tree for d, r in hist.get(t, []) if "liege" in r and w0 <= d[0] <= w1)
    dep["dated liege changes"] = liege_changes
    dep["dated succession law entries"] = sum(1 for t in tree for d, r in hist.get(t, []) if "laws" in r)
    successions = 0
    for t, ss in spans.items():
        for (a1, b1, h1), (a2, b2, h2) in zip(ss, ss[1:]):
            c2 = chars.get(h2)
            if c2 and h1 in (c2["father"], c2["mother"]):
                successions += 1
    dep["successions parent to child on the same title"] = successions
    rep["dependencies_available"] = dict(dep)
    rep["kb"] = {"entities": len(kb.entities), "statements": len(kb.statements),
                 "by_status": dict(Counter(s.status for s in kb.statements)),
                 "independent_statements": sum(1 for s in kb.statements if s.independent)}
    return kb, rep
