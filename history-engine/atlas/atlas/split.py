"""Train / evaluation split of the Atlas (see ../evaluation.toml)."""

from __future__ import annotations

import json
import tomllib

from .bridge import to_overlay
from .catalogue import ROOT, VALIDATION_PERIODS, load_events

EVALUATION = ROOT / "evaluation.toml"


def held_out_periods(path=EVALUATION) -> list[tuple[int, int]]:
    cfg = tomllib.loads(path.read_text(encoding="utf-8"))
    out = []
    for p in cfg["held_out"]:
        a, b = (int(x) for x in p.split(".."))
        assert (a, b) in VALIDATION_PERIODS, p
        out.append((a, b))
    return out


def split(events=None, periods=None) -> tuple[dict, list[dict]]:
    """(training overlay, evaluation records). An event is held out when it starts in
    a held-out period. The training overlay drops held-out events and every link into
    or out of them, so a rule fitted on it cannot have seen them."""
    events = events if events is not None else load_events()
    periods = periods if periods is not None else held_out_periods()
    held = {e.id for e in events if any(a <= e.start.year <= b for a, b in periods)}
    full = to_overlay(events)
    train = dict(full, id="world_events_atlas_train", anchors=[])
    for a in full["anchors"]:
        eid = a["id"][6:]
        if eid in held:
            continue
        a = dict(a, requires=[r for r in a["requires"] if r["anchor"][6:] not in held])
        train["anchors"].append(a)
    by_id = {e.id: e for e in events}
    evaluation = [{"id": eid, "year": by_id[eid].start.year, "name": by_id[eid].raw["name"],
                   "family": by_id[eid].raw["family"], "outcome": by_id[eid].raw.get("outcome"),
                   "winner": by_id[eid].raw.get("winner"), "sides": by_id[eid].raw.get("sides"),
                   "causes": by_id[eid].causes}
                  for eid in sorted(held, key=lambda i: by_id[i].start.key())]
    return train, evaluation


def write() -> tuple[int, int]:
    train, ev = split()
    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    (out / "train_overlay.json").write_text(json.dumps(train, ensure_ascii=False), encoding="utf-8")
    (out / "eval_events.json").write_text(json.dumps(ev, indent=1, ensure_ascii=False), encoding="utf-8")
    return len(train["anchors"]), len(ev)
