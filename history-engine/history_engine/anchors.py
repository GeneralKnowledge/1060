"""Turn a world file into anchors.

An anchor is one recorded fact with a date and the things it depends on:

- `requires`: other anchors that must have happened first (the cause links).
- `alive`: polities that must exist when its date arrives.

An untouched run fires every anchor on its date. After an intervention, an
anchor whose conditions fail is released instead of fired.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Order of events inside one year: endings before beginnings, so a successor
# can depend on its predecessor's end in the same year.
KIND_ORDER = {"reign_end": 0, "relation_end": 1, "polity_end": 2, "polity_start": 3,
              "border": 4, "reign_start": 5, "relation_start": 6}


@dataclass(frozen=True)
class Anchor:
    id: str
    year: int
    kind: str
    subject: str
    requires: tuple = ()
    alive: tuple = ()
    data: dict = field(default_factory=dict, compare=False)

    @property
    def order(self) -> tuple:
        return (self.year, KIND_ORDER[self.kind], self.id)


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

    out.sort(key=lambda a: a.order)
    ids = {a.id for a in out}
    assert len(ids) == len(out), "duplicate anchor ids"
    for a in out:
        missing = [r for r in a.requires if r not in ids]
        assert not missing, f"{a.id} requires unknown anchors {missing}"
    stats["anchors"] = len(out)
    return out, stats
