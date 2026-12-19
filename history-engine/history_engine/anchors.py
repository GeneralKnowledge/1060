"""Turn a world file into anchors.

An anchor is one recorded fact with a date and the things it depends on:

- `requires`: other anchors that must have happened first (the cause links).
- `alive`: polities that must exist when its date arrives.

- `persons`: people who must still be alive.
- `soft`: anchors that contributed without being necessary. Losing one does
  not release this anchor; it is recorded as weakened.

An untouched run fires every anchor on its date. After an intervention, an
anchor whose conditions fail is released instead of fired.

Three kinds of historical information are kept apart:

- hard anchor: a recorded fact that depends only on its own subject existing
  (a border change, a death). It replays unless an intervention reaches it.
- conditional anchor: a recorded fact that depends on other facts (a
  succession that needs the previous reign to end, a war that needs a claim).
- pressure: a tendency, not an event (see `Pressure`). It never forces an
  outcome and is never released; the free simulation will read it.

Every anchor carries `evidence`: source, status (verified, corroborated,
inferred, unknown, generated), date resolution and whether the source is an
independent record or game-derived.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

# Order of events inside one year: endings before beginnings, so a successor
# can depend on its predecessor's end in the same year.
KIND_ORDER = {"reign_end": 0, "relation_end": 1, "polity_end": 2, "polity_start": 3,
              "border": 4, "reign_start": 5, "relation_start": 6,
              # kinds added by causal-chain overlays (order among them comes from their requires)
              "claim": 7, "war_start": 7, "battle": 7, "war_end": 7, "death": 7, "event": 7}
HARD_LINKS = ("necessary", "triggering")       # losing one releases the dependent anchor
SOFT_LINKS = ("contributing", "enabling")      # losing one only weakens it


@dataclass(frozen=True)
class Anchor:
    id: str
    year: int
    kind: str
    subject: str
    requires: tuple = ()
    alive: tuple = ()
    data: dict = field(default_factory=dict, compare=False)
    persons: tuple = field(default=(), compare=False)
    soft: tuple = field(default=(), compare=False)
    tier: str = field(default="hard", compare=False)          # hard | conditional
    evidence: dict = field(default_factory=dict, compare=False)

    @property
    def order(self) -> tuple:
        return (self.year, KIND_ORDER[self.kind], self.id)


@dataclass(frozen=True)
class Pressure:
    """A historical tendency (for example steppe consolidation, or a trade
    route favouring a city). Carried through every run unchanged; it informs
    the free simulation and never forces or blocks an event."""

    id: str
    scope: str                 # entity id or region the tendency applies to
    kind: str
    strength: float            # 0..1
    valid_from: int
    valid_to: int
    evidence: dict = field(default_factory=dict)


_EVIDENCE = {
    "polity": {"source": "cliopatria", "status": "verified", "resolution": "year", "independent": True},
    "reign": {"source": "wikidata", "status": "verified", "resolution": "year", "independent": True},
    "relation": {"source": "cliopatria", "status": "verified", "resolution": "year", "independent": True},
}


def _classify(a: Anchor, linked: set) -> Anchor:
    """Tier and evidence for an anchor built from the base world."""
    group = "reign" if a.kind.startswith("reign") else "relation" if a.kind.startswith("relation") else "polity"
    ev = dict(_EVIDENCE[group])
    own = a.subject.split(":")[0] if group != "relation" else a.subject
    other = [r for r in a.requires if not r.startswith(own + ":")]
    if a.id in linked:
        ev["cause_link"] = {"source": "invadergis", "status": "inferred", "confidence": "low",
                            "note": "source marks its records as draft"}
    persons = (a.data["person"],) if a.kind == "reign_start" else ()
    return replace(a, tier="conditional" if other or a.kind == "reign_start" and len(a.requires) > 1 else "hard",
                   evidence=ev, persons=persons)


def canonical(anchors: list) -> str:
    """Stable text form of what replay depends on, for hashing a baseline."""
    import json
    return json.dumps([[a.id, a.year, a.kind, a.subject, list(a.requires), list(a.alive)] for a in anchors],
                      separators=(",", ":"))


def person_key(ref: str) -> str:
    """The engine keys people by bare Wikidata id; overlays may write wd:Q...."""
    return ref[3:] if ref.startswith("wd:") else ref


def apply_overlay(anchors: list, overlay: dict) -> list:
    """Add a hand-built causal chain to a set of anchors. New anchors are added
    and existing ones gain extra conditions. Each link says whether it is
    documented or inferred, and whether it is necessary or only contributing."""
    by_id = {a.id: a for a in anchors}

    def split(links):
        hard = tuple(x["anchor"] for x in links if x["type"] in HARD_LINKS)
        soft = tuple(x["anchor"] for x in links if x["type"] in SOFT_LINKS)
        assert len(hard) + len(soft) == len(links), "unknown link type"
        return hard, soft

    def roles_of(spec):
        """Roles as [{person, role, needed}]. A needed person is the event; anyone
        else holds a role someone else could fill."""
        roles = spec.get("roles") or spec.get("data", {}).get("roles") or []
        for r in roles:
            assert {"person", "role"} <= set(r), f"{spec.get('id', spec.get('anchor'))}: a role needs person and role"
        return [{**r, "needed": bool(r.get("needed", False))} for r in roles]

    def needed(roles, persons):
        extra = [person_key(r["person"]) for r in roles if r["needed"] and r["person"].startswith(("wd:", "Q"))]
        return tuple(dict.fromkeys(list(persons) + extra))

    for spec in overlay.get("anchors", []):
        assert spec["id"] not in by_id, spec["id"]
        hard, soft = split(spec.get("requires", []))
        roles = roles_of(spec)
        by_id[spec["id"]] = Anchor(
            spec["id"], spec["year"], spec["kind"], spec["subject"], requires=hard,
            alive=tuple(spec.get("alive", ())), persons=needed(roles, spec.get("persons", ())), soft=soft,
            tier=spec.get("tier", "conditional" if hard else "hard"), evidence=spec.get("evidence", {}),
            data={**spec.get("data", {}),
                  "text": spec["text"], "name": spec.get("name", spec["text"]), "person": spec.get("person"), "links": spec.get("requires", []),
                  "roles": roles, "overlay": overlay["id"]})
    for spec in overlay.get("extend", []):
        a = by_id[spec["anchor"]]
        hard, soft = split(spec.get("requires", []))
        data = dict(a.data)
        data["links"] = data.get("links", []) + spec.get("requires", [])
        roles = roles_of(spec)
        data["roles"] = data.get("roles", []) + roles
        by_id[a.id] = replace(a, requires=a.requires + tuple(h for h in hard if h not in a.requires),
                              soft=a.soft + soft, persons=needed(roles, a.persons + tuple(spec.get("persons", ()))),
                              tier="conditional" if hard else a.tier, data=data)
    out = sorted(by_id.values(), key=lambda a: a.order)
    for a in out:
        missing = [r for r in a.requires + a.soft if r not in by_id]
        assert not missing, f"{a.id} refers to unknown anchors {missing}"
    return out


def _latest(history: dict[str, list], polity: str, year: int) -> str | None:
    """Id of the polity's most recent start, border or end anchor at or before `year`."""
    best = None
    for y, aid in history.get(polity, []):
        if y <= year:
            best = aid
    return best


def build_anchors(world: dict) -> tuple[list[Anchor], dict]:
    w0, w1 = world["window"]
    out: list[Anchor] = []
    history: dict[str, list] = {}      # polity -> [(year, anchor id)] in date order
    first_start: dict[str, tuple] = {}  # polity -> (year, index into out) of its first start
    starts: dict[str, list] = {}        # polity -> [(year, start anchor id)]
    stats = {"dropped_relations": 0, "cause_links": 0}
    linked: set = set()

    for pid in sorted(world["polities"]):
        p = world["polities"][pid]
        prev_end = None
        for k, span in enumerate(p["spans"]):
            a, b = span[0]["from"], span[-1]["to"]
            start = Anchor(f"{pid}:start:{a}", a, "polity_start", pid,
                           requires=(prev_end,) if prev_end else (),
                           data={"area": span[0]["area"], "initial": a == w0 and k == 0})
            if k == 0:
                first_start[pid] = (a, len(out))
            out.append(start)
            history.setdefault(pid, []).append((a, start.id))
            starts.setdefault(pid, []).append((a, start.id))
            last = start.id
            for seg in span[1:]:
                bd = Anchor(f"{pid}:border:{seg['from']}", seg["from"], "border", pid,
                            requires=(last,), alive=(pid,), data={"area": seg["area"]})
                out.append(bd)
                history[pid].append((seg["from"], bd.id))
                last = bd.id
            if b < w1:
                end = Anchor(f"{pid}:end:{b + 1}", b + 1, "polity_end", pid,
                             requires=(start.id,), alive=(pid,))
                out.append(end)
                history[pid].append((b + 1, end.id))
                prev_end = end.id
            else:
                prev_end = None

    # Cause links between polities: a successor or fragment appears only if the
    # polity it came from was in the recorded state at that date.
    for ln in world.get("links", []):
        if ln["kind"] not in ("succession", "fragmentation"):
            continue
        src, dst = ln["from_polity"], ln["to_polity"]
        if dst not in first_start:
            continue
        year, idx = first_start[dst]
        if year <= w0:
            continue
        dep = _latest(history, src, year)
        if dep is None or dep in out[idx].requires:
            continue
        a = out[idx]
        out[idx] = Anchor(a.id, a.year, a.kind, a.subject, a.requires + (dep,), a.alive,
                          {**a.data, "from": src, "link": ln["kind"], "source": ln["source"]})
        stats["cause_links"] += 1
        linked.add(out[idx].id)

    def alive_at(pid: str, year: int) -> bool:
        return any(sp[0]["from"] <= year <= sp[-1]["to"] for sp in world["polities"][pid]["spans"])

    def span_end(pid: str, year: int) -> int:
        for sp in world["polities"][pid]["spans"]:
            if sp[0]["from"] <= year <= sp[-1]["to"]:
                return sp[-1]["to"]
        return year

    for pid in sorted(world["polities"]):
        prev = None  # (end year, end anchor id)
        for r in world["polities"][pid].get("reigns", []):
            rid = f"{pid}:reign:{r['person']}:{r['from']}"
            req = [_latest(starts, pid, r["from"])]
            if prev and prev[0] <= r["from"]:
                req.append(prev[1])
            data = {"person": r["person"], "name": r["name"]}
            out.append(Anchor(rid + ":start", r["from"], "reign_start", pid,
                              requires=tuple(x for x in req if x), alive=(pid,), data=data))
            end_id = rid + ":end"
            out.append(Anchor(end_id, r["to"], "reign_end", pid,
                              requires=(rid + ":start",), alive=(pid,), data=data))
            if prev is None or r["to"] >= prev[0]:
                prev = (r["to"], end_id)

    seen = set()
    for rel in world.get("relations", []):
        comps = tuple(rel["components"])
        a = rel["from"]
        if not all(alive_at(c, a) for c in comps):
            stats["dropped_relations"] += 1
            continue
        b = min([rel["to"]] + [span_end(c, a) for c in comps])
        rid = f"rel:{rel['kind']}:{'+'.join(comps)}:{a}"
        if rid in seen:
            continue
        seen.add(rid)
        data = {"name": rel["name"], "kind": rel["kind"], "components": list(comps)}
        out.append(Anchor(rid + ":start", a, "relation_start", rid,
                          requires=tuple(x for x in (_latest(starts, c, a) for c in comps) if x),
                          alive=comps, data=data))
        if b < w1:
            out.append(Anchor(rid + ":end", b + 1, "relation_end", rid,
                              requires=(rid + ":start",), alive=comps, data=data))

    out = [_classify(a, linked) for a in out]
    out.sort(key=lambda a: a.order)
    ids = {a.id for a in out}
    assert len(ids) == len(out), "duplicate anchor ids"
    for a in out:
        missing = [r for r in a.requires if r not in ids]
        assert not missing, f"{a.id} requires unknown anchors {missing}"
    stats["anchors"] = len(out)
    stats["hard"] = sum(1 for a in out if a.tier == "hard")
    stats["conditional"] = len(out) - stats["hard"]
    return out, stats
