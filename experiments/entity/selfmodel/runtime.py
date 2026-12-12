"""The Self Model runtime: validate, rate-limit, apply, audit, persist (IDENTITY_SPEC 3, 5.3, 6).

Deterministic and model-free. Every proposal becomes one change record (identity/0.1 `change`) with outcome
applied / clipped / held / rejected; applied and clipped ones write a new item version (identity/0.1 `item`).
Changes are hash-chained in an audit log. Storage is always SQLite (a file, or ":memory:"); one proposal = one
transaction (item version + change + audit + counters), so a crash can't leave a change without its audit record.
A proposal that carries a change_id already seen is not applied again (idempotent retries). The stored schema
version is checked on load; older versions go through explicit migrations, unknown ones are refused."""
from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
from collections import Counter

DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS
OWNER_LAYERS = {"core", "value"}
LAYERS = ["core", "value", "temperament", "style", "interest", "opinion", "belief", "question", "goal", "preference",
          "relationship", "self_story"]
OWNER_OPS = {"lock", "unlock", "revert", "reset"}
SCHEMA = "identity/0.1"
GLOBAL_LAYERS = {"temperament", "style", "interest", "opinion", "belief", "preference", "goal", "question", "self_story"}


class UnsupportedSchema(Exception):
    pass


class IdempotencyConflict(Exception):
    """The same change_id was retried with a different proposal."""


# Explicit migrations: stored schema version -> function(SelfModel) that upgrades the database in place and returns
# the new version string. None exist yet; legacy resident identities come in through legacy.import_resident().
MIGRATIONS: dict = {}

# Rates and thresholds (IDENTITY_SPEC 6.2 / 6.3). Owner-tunable; the Lab may vary them (L-Q2 / Q2).
RULES = {
    "temperament_week": 0.03,          # |current change| per dimension per week
    "temperament_min_evidence": 3,     # episodes pointing the same way
    "set_point_90d": 0.05,             # |set point change| per dimension per 90 days
    "set_point_weeks": 4,              # weekly reviews with current on the same side of the set point
    "set_point_min_gap": 0.02,         # ... by at least this much
    "set_point_people": 3,
    "baseline_window_weeks": 4,        # Q2b: set points answer to deviation from a frozen reference baseline
    "baseline_alpha": 0.25,            # how far the reference moves toward each finished window (slow on purpose)
    "baseline_min_dev": 2.0,           # mean net signals per week above/below the reference (signals given as counts)
    "baseline_min_valence_dev": 0.2,   # valence (net / all signals) above/below the reference (signals given with n)
    "pull_half_life_days": 30,         # current -> set point
    "single_source": 0.4,              # max share of evidence weight from one person (global changes)
    "interest_up_week": 0.15, "interest_down_week": 0.10, "interest_new_active_week": 2,
    "interest_activate_strength": 0.3, "interest_activate_episodes": 3, "interest_activate_days": 2,
    "interest_half_life_days": 60, "interest_fading": 0.15, "interest_dormant": 0.05,
    "opinion_min_evidence": 2, "opinion_first_confidence": 0.6, "opinion_revise_days": 14,
    "style_days": 14, "style_min_evidence": 2, "relationship_min_evidence": 2, "goal_week": 1,
    "belief_min_sources": 2,
}

# Interest subjects: no stop-words, no lone generic words (the current sim's interests included "let" and "don").
STOP = set("""a an the and or but if then so to of in on at for with from by about as is are was were be been being
do does did done don doesn didn can could will would should may might must let lets get got go going make made
just like really very much many more most some any all this that these those it its i you he she we they me him her
us them my your our their what which who whom when where why how not no yes ok okay yeah thanks thank help sorry
question answer error check keep point used there there's here thing things stuff something anything everything
people person time day today good bad nice great well know think want need use using way lot""".split())
GENERIC = {"help", "question", "answer", "error", "check", "point", "thing", "stuff", "today", "people", "time",
           "local", "models", "track", "reset", "function", "station"}


def slug(s):
    return re.sub(r"[^A-Za-z0-9_-]+", "-", s.strip().lower()).strip("-")[:60] or "x"


def canon(d):
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def subject_ok(key):
    k = key.strip().lower()
    ws = re.findall(r"[a-z0-9']+", k)
    if not ws or len(k) < 4 or all(w in STOP for w in ws):
        return False
    if len(ws) == 1 and (ws[0] in GENERIC or ws[0] in STOP):
        return False
    return True


class SelfModel:
    def __init__(self, entity_id, t0_ms, evidence=None, path=None, device="cloud", rules=None, _fresh=True):
        self.entity_id, self.t0_ms, self.device = entity_id, int(t0_ms), device
        self.evidence = evidence or (lambda mid: None)
        self.rules = dict(RULES, **(rules or {}))
        self.path = path or ":memory:"
        self._fault = None                      # tests: name of a step at which to simulate a crash
        self._clear()
        self.db = sqlite3.connect(self.path, isolation_level=None)   # explicit BEGIN / COMMIT in apply()
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS meta(k TEXT PRIMARY KEY, v TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS versions(seq INTEGER PRIMARY KEY, item_id TEXT UNIQUE, json TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS changes(seq INTEGER PRIMARY KEY, change_id TEXT UNIQUE, json TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS audit(seq INTEGER PRIMARY KEY, json TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS reflections(rid TEXT PRIMARY KEY, at_ms INTEGER NOT NULL, plan TEXT NOT NULL);""")
        if _fresh:
            self.db.execute("BEGIN")
            self._meta("schema", SCHEMA)
            self._meta("identity", {"entity_id": entity_id, "t0_ms": self.t0_ms, "device": device, "rules": self.rules})
            self._meta("state", self.state)
            self.db.execute("COMMIT")

    def _clear(self):
        self.items: dict[tuple, dict] = {}      # (layer, key) -> current version (active or retracted)
        self.versions: list[dict] = []          # every item version, in order
        self.changes: list[dict] = []
        self.audit: list[dict] = []
        self.by_change: dict[str, dict] = {}
        self.state = {"rate": {}, "reviews": [], "seed_sha256": None, "n": 0, "version": 0, "idem": {}}

    # ------------------------------------------------------------------ persistence
    def _meta(self, k, v):
        self.db.execute("INSERT OR REPLACE INTO meta VALUES(?,?)", (k, canon(v)))

    def _read_all(self):
        """(Re)build every in-memory structure from the database: the database is the source of truth."""
        self._clear()
        meta = {k: json.loads(v) for k, v in self.db.execute("SELECT k, v FROM meta")}
        self.state = meta["state"]
        for (j,) in self.db.execute("SELECT json FROM versions ORDER BY seq"):
            it = json.loads(j)
            self.versions.append(it)
            self.items[(it["layer"], it["key"])] = it
        self.changes = [json.loads(j) for (j,) in self.db.execute("SELECT json FROM changes ORDER BY seq")]
        self.audit = [json.loads(j) for (j,) in self.db.execute("SELECT json FROM audit ORDER BY seq")]
        self.by_change = {c["change_id"]: c for c in self.changes}

    @classmethod
    def load(cls, path, evidence=None):
        db = sqlite3.connect(path)
        meta = {k: json.loads(v) for k, v in db.execute("SELECT k, v FROM meta")}
        db.close()
        stored = meta.get("schema")
        if stored != SCHEMA and stored not in MIGRATIONS:
            raise UnsupportedSchema(f"{path}: stored schema {stored!r}; this runtime reads {SCHEMA} "
                                    f"(migrations from: {sorted(MIGRATIONS) or 'none'})")
        m = meta["identity"]
        sm = cls(m["entity_id"], m["t0_ms"], evidence, path, m["device"], m["rules"], _fresh=False)
        while stored != SCHEMA:
            stored = MIGRATIONS[stored](sm)
            sm._meta("schema", stored)
        sm._read_all()
        return sm

    def close(self):
        self.db.close()

    # ------------------------------------------------------------------ reading
    def get(self, layer, key):
        it = self.items.get((layer, key))
        return it if it and it["status"] == "active" else None

    def value(self, layer, key, default=None):
        it = self.get(layer, key)
        return it["value"] if it else default

    def layer(self, layer):
        return {k: it for (l, k), it in sorted(self.items.items()) if l == layer and it["status"] == "active"}

    def dim(self, key, field="current"):
        return self.value("temperament", key)[field]

    def snapshot(self, now_ms):
        items = [it for _, it in sorted(self.items.items()) if it["status"] == "active"]
        snap = {"contract": SCHEMA, "entity_id": self.entity_id, "version": self.state["version"],
                "taken_at_ms": int(now_ms), "items": items}
        if self.state["seed_sha256"]:
            snap["seed_sha256"] = self.state["seed_sha256"]
        return json.loads(canon(snap))          # a copy: later changes never alter a snapshot already taken

    def snapshot_sha256(self):
        return hashlib.sha256(canon(self.snapshot(0)).encode()).hexdigest()

    # ------------------------------------------------------------------ seeding
    @classmethod
    def create(cls, entity_id, seed, t0_ms, evidence=None, path=None, device="cloud", rules=None, owner="owner"):
        """seed: dims.seed_items(...) list. Written as owner changes (explicit), so the seed is in the change log."""
        sm = cls(entity_id, t0_ms, evidence, path, device, rules)
        sm.state["seed_sha256"] = hashlib.sha256(canon([{k: s[k] for k in ("layer", "key", "value", "locked")}
                                                        for s in seed]).encode()).hexdigest()
        for s in seed:
            sm.apply({"op": "create", "layer": s["layer"], "key": s["key"], "proposed_value": s["value"],
                      "lock": s["locked"], "why": s.get("why", "owner's seed"),
                      "proposer": {"kind": "person", "id": owner}, "provenance": s["provenance"]}, t0_ms)
        return sm

    # ------------------------------------------------------------------ helpers
    def _week(self, now_ms):
        return (now_ms - self.t0_ms) // WEEK_MS

    def _day(self, now_ms):
        return (now_ms - self.t0_ms) // DAY_MS

    def _rate(self, key, window, add=None):
        k = f"{key}|{window}"
        if add is not None:
            self.state["rate"][k] = round(self.state["rate"].get(k, 0.0) + add, 6)
        return self.state["rate"].get(k, 0.0)

    def _ev(self, mids):
        out = []
        for m in mids:
            e = self.evidence(m)
            if e is None or e.get("status", "active") != "active":
                return None
            out.append(e)
        return out

    def _max_share(self, evs):
        w = Counter()
        for e in evs:
            ppl = e.get("people") or ["(none)"]
            for p in ppl:
                w[p] += 1 / len(ppl)
        total = sum(w.values())
        return (max(w.values()) / total) if total else 1.0

    def _id(self, prefix):
        self.state["n"] += 1
        return f"{prefix}_{slug(self.entity_id)}_{self.state['n']:06d}"

    # ------------------------------------------------------------------ the one entry point
    def apply(self, p, now_ms):
        """One proposal -> one change record, in one transaction. Retrying a change_id returns the first record."""
        now_ms = int(now_ms)
        cid = p.get("change_id")
        body = None
        if cid is not None:
            body = hashlib.sha256(canon({k: v for k, v in p.items() if k != "change_id"}).encode()).hexdigest()
            if cid in self.by_change:
                if self.state["idem"].get(cid) != body:
                    raise IdempotencyConflict(cid)
                return self.by_change[cid]
        self.db.execute("BEGIN")
        try:
            c = self._apply(p, now_ms)
            if cid is not None:
                self.state["idem"][cid] = body
            self._meta("state", self.state)
            self._crash_point("before_commit")
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            self._read_all()             # memory back to exactly what is committed
            raise
        return c

    def reflect(self, rid, make_plan, now_ms):
        """A reflection record (IDENTITY_SPEC 5.1): the plan of proposals is stored first, then each proposal is applied
        under its own change_id. A retried reflection (crash, interruption) re-applies the stored plan, so nothing is
        applied twice and nothing is re-planned from a state the first attempt already changed."""
        row = self.db.execute("SELECT plan FROM reflections WHERE rid=?", (rid,)).fetchone()
        if row:
            plan = json.loads(row[0])
        else:
            plan = make_plan()
            for i, p in enumerate(plan):
                p.setdefault("change_id", f"chg_{slug(rid)}_{i:03d}")
            self.db.execute("BEGIN")
            self.db.execute("INSERT INTO reflections VALUES(?,?,?)", (rid, int(now_ms), canon(plan)))
            self.db.execute("COMMIT")
        return [self.apply(dict(p), now_ms) for p in plan]

    def reflections(self):
        return [{"rid": r, "at_ms": t, "plan": json.loads(pl)} for r, t, pl in
                self.db.execute("SELECT rid, at_ms, plan FROM reflections ORDER BY at_ms, rid")]

    def history(self, layer, key):
        """How an item became what it is: every version, oldest first, with the change that produced it."""
        return [{"version": v["version"], "value": v["value"], "status": v["status"],
                 "change": self.by_change.get(v["change_id"])}
                for v in self.versions if v["layer"] == layer and v["key"] == key]

    def _crash_point(self, name):
        if self._fault == name:
            raise RuntimeError(f"simulated crash at {name}")

    def _apply(self, p, now_ms):
        layer, key, op = p["layer"], p["key"], p["op"]
        who = p["proposer"]
        cid = p.get("change_id") or self._id("chg")
        c = {"contract": SCHEMA, "change_id": cid, "layer": layer, "key": key, "op": op,
             "proposer": who, "proposed_at_ms": now_ms, "why": p.get("why") or op}
        for f in ("delta", "proposed_value", "extractor", "activity_id", "confidence"):
            if p.get(f) is not None:
                c[f] = p[f]
        if p.get("evidence") is not None:
            c["evidence"] = list(p["evidence"])
        res = self._decide(p, now_ms)
        outcome, reason = res[0], res[1]
        c["outcome"] = outcome
        if reason:
            c["outcome_reason"] = reason
        if outcome in ("applied", "clipped"):
            new_value, applied_delta, extra = res[2], res[3], res[4] if len(res) > 4 else {}
            if outcome == "clipped":
                c["applied_delta"] = applied_delta
            item = self._write(p, c, new_value, now_ms, **extra)
            c["result_item_id"] = item["item_id"]
            self.state["version"] += 1
        self._crash_point("before_audit")
        self._audit(c)
        self.changes.append(c)
        self.by_change[cid] = c
        self.db.execute("INSERT INTO changes(change_id, json) VALUES(?,?)", (cid, canon(c)))
        return c

    def _write(self, p, c, value, now_ms, lock=None, status="active", evidence=None):
        layer, key = p["layer"], p["key"]
        prev = self.items.get((layer, key))
        who = p["proposer"]
        if who["kind"] == "person":
            prov = dict(p["provenance"], created_at_ms=now_ms) if p.get("provenance") else \
                {"sources": [{"type": "event", "ref": f"{who['id']}:{c['change_id']}"}],
                 "created_at_ms": now_ms, "app": "entity", "device": self.device, "method": "explicit"}
        else:
            ev = p.get("evidence") or []
            srcs = [{"type": "item", "ref": e} for e in ev] or [{"type": "item", "ref": prev["item_id"] if prev else "seed"}]
            prov = {"sources": srcs, "created_at_ms": now_ms, "app": "entity", "device": self.device,
                    "method": "inferred", "extractor": p.get("extractor") or f"runtime/{p.get('why', 'rule')}"[:128],
                    "confidence": p.get("confidence", 1.0)}
        n = (prev["version"] + 1) if prev else 1
        item = {"contract": SCHEMA, "item_id": f"idn_{slug(layer)}_{slug(key)[:50]}_v{n}", "layer": layer,
                "key": key, "value": value, "version": n, "status": status,
                "locked": prev["locked"] if (prev and lock is None) else bool(lock), "provenance": prov,
                "change_id": c["change_id"]}
        if prov["method"] == "inferred":
            ev = list(evidence if evidence is not None else (p.get("evidence") or []))
            item["evidence"] = ev
        scope = p.get("scope") or (prev.get("scope") if prev else None)
        if scope:
            item["scope"] = scope
        if prev:
            item["supersedes"] = prev["item_id"]
            prev["status"], prev["superseded_by"] = "superseded", item["item_id"]
            self.db.execute("UPDATE versions SET json=? WHERE item_id=?", (canon(prev), prev["item_id"]))
        self.items[(layer, key)] = item
        self.versions.append(item)
        self.db.execute("INSERT INTO versions(item_id, json) VALUES(?,?)", (item["item_id"], canon(item)))
        return item

    def _audit(self, c):
        prev = self.audit[-1]["hash"] if self.audit else "0" * 64
        h = hashlib.sha256((prev + canon(c)).encode()).hexdigest()
        rec = {"audit_id": f"aud_{slug(self.entity_id)}_{len(self.audit) + 1:06d}", "change_id": c["change_id"],
               "outcome": c["outcome"], "prev": prev, "hash": h, "change_sha256": hashlib.sha256(canon(c).encode()).hexdigest()}
        c["audit_id"] = rec["audit_id"]
        self.audit.append(rec)
        self.db.execute("INSERT INTO audit(json) VALUES(?)", (canon(rec),))

    def verify_audit(self, from_disk=True):
        """True if every change has exactly one audit record and the hash chain over the change bodies is intact.
        Reads the database by default, so an edit to a stored row is caught, not only one in memory."""
        if from_disk:
            changes = [json.loads(j) for (j,) in self.db.execute("SELECT json FROM changes ORDER BY seq")]
            audit = [json.loads(j) for (j,) in self.db.execute("SELECT json FROM audit ORDER BY seq")]
        else:
            changes, audit = self.changes, self.audit
        prev = "0" * 64
        if len(audit) != len(changes):
            return False
        for rec, c in zip(audit, changes):
            if rec["change_id"] != c["change_id"] or rec["outcome"] != c["outcome"]:
                return False
            body = {k: v for k, v in c.items() if k != "audit_id"}
            if rec["prev"] != prev or hashlib.sha256((prev + canon(body)).encode()).hexdigest() != rec["hash"]:
                return False
            prev = rec["hash"]
        return True

    # ------------------------------------------------------------------ rules
    def _decide(self, p, now_ms):
        layer, key, op, who = p["layer"], p["key"], p["op"], p["proposer"]["kind"]
        R = self.rules
        if layer not in LAYERS:
            return ("rejected", "unknown_layer")
        cur = self.get(layer, key)
        if op in OWNER_OPS:
            if who != "person":
                return ("rejected", "owner_only")
            return self._owner_op(p, cur, now_ms)
        if layer in OWNER_LAYERS and who != "person":
            return ("rejected", "owner_layer")
        if cur and cur["locked"] and who != "person":
            return ("rejected", "locked")
        evs = []
        if who == "model":
            if not p.get("evidence"):
                return ("rejected", "missing_evidence")
            if p.get("confidence") is None or not p.get("extractor"):
                return ("rejected", "missing_confidence_or_extractor")
            evs = self._ev(p["evidence"])
            if evs is None:
                return ("rejected", "unknown_or_inactive_evidence")
            scope = p.get("scope") or (cur.get("scope") if cur else None) or "public"
            if layer in GLOBAL_LAYERS and scope != "public":
                return ("rejected", "scope: global layers are public")
            if any(e.get("scope", "public") not in ("public", scope) for e in evs):
                return ("rejected", "out_of_scope_evidence")
        if who == "person":
            v = p.get("proposed_value")
            if layer == "temperament" and cur and p.get("delta") is not None:
                v = dict(cur["value"], current=round(min(cur["value"]["hi"], max(cur["value"]["lo"],
                                                                                 cur["value"]["current"] + p["delta"])), 4))
            if v is None:
                return ("rejected", "no_value")
            return ("applied", None, v, None, {"lock": p.get("lock")})
        if layer == "temperament":
            return self._temperament(p, cur, evs, now_ms)
        if layer == "interest":
            return self._interest(p, cur, evs, now_ms)
        if layer in ("opinion", "belief"):
            return self._stance(p, cur, evs, now_ms)
        # style, preference, relationship, question, goal, self_story
        if op == "retire":
            if not cur:
                return ("rejected", "no_item")
            return ("applied", None, cur["value"], None, {"status": "retracted"})
        if p.get("proposed_value") is None:
            return ("rejected", "no_value")
        if layer == "style":
            if len(evs) < R["style_min_evidence"]:
                return ("held", "threshold")
            if self._max_share(evs) > R["single_source"]:
                return ("held", "single_source")
            if now_ms - self._rate(f"style:{key}", "last", None) < R["style_days"] * DAY_MS and cur and cur["version"] > 1:
                return ("held", "rate_limit")
            self.state["rate"][f"style:{key}|last"] = now_ms
        elif layer == "relationship":
            if who == "model" and len([e for e in evs if key in (e.get("people") or [])]) < R["relationship_min_evidence"]:
                return ("held", "threshold")
        elif layer == "goal":
            if not cur and self._rate("goal:new", self._week(now_ms)) >= R["goal_week"]:
                return ("held", "rate_limit")
            if not cur:
                self._rate("goal:new", self._week(now_ms), 1)
        return ("applied", None, p["proposed_value"], None)

    def _temperament(self, p, cur, evs, now_ms):
        R, op, key = self.rules, p["op"], p["key"]
        if not cur:
            return ("rejected", "no_item")
        v = cur["value"]
        delta = float(p.get("delta") or 0.0)
        if op not in ("strengthen", "weaken", "revise") or delta == 0 or \
                (op == "strengthen" and delta < 0) or (op == "weaken" and delta > 0):
            return ("rejected", "bad_op")
        model = p["proposer"]["kind"] == "model"
        if op in ("strengthen", "weaken"):
            if model:
                if len(set(p["evidence"])) < R["temperament_min_evidence"]:
                    return ("held", "threshold")
                if self._max_share(evs) > R["single_source"]:
                    return ("held", "single_source")
                used = self._rate(f"temp:{key}", self._week(now_ms))
                room = max(0.0, R["temperament_week"] - used)
                step = math.copysign(min(abs(delta), room), delta)
            else:
                step = delta                      # runtime: elastic pull
            new = min(v["hi"], max(v["lo"], v["current"] + step))
            step = round(new - v["current"], 6)
            if abs(step) < 1e-6:
                return ("held", "rate_limit" if model and room <= 1e-9 else "bounds")
            if model:
                self._rate(f"temp:{key}", self._week(now_ms), abs(step))
            clipped = model and abs(step) + 1e-9 < abs(delta)
            nv = dict(v, current=round(new, 4))
            return ("clipped", "rate_limit" if room + 1e-9 < abs(delta) else "bounds", nv, round(step, 4)) if clipped \
                else ("applied", None, nv, None)
        # revise = set point
        if model:
            revs = [r for r in self.state["reviews"] if r["key"] == key][-R["set_point_weeks"]:]
            sign = 1 if delta > 0 else -1
            if len(revs) < R["set_point_weeks"] or any(r["gap"] * sign < R["set_point_min_gap"] for r in revs):
                return ("held", "threshold")
            if len({x for e in evs for x in (e.get("people") or [])}) < R["set_point_people"]:
                return ("held", "threshold")
            if self._max_share(evs) > R["single_source"]:
                return ("held", "single_source")
            dev = self.state.get("deviation", {}).get(key)
            if not dev or dev["week"] != self._week(now_ms) or dev["dev"] * sign < R["baseline_min_valence_dev" if dev.get("unit") == "valence" else "baseline_min_dev"]:
                return ("held", "baseline: no sustained deviation from the reference")
            win = self._day(now_ms) // 90
            room = max(0.0, R["set_point_90d"] - self._rate(f"sp:{key}", win))
        else:
            room, win = abs(delta), None
        step = math.copysign(min(abs(delta), room), delta)
        new = min(v["hi"], max(v["lo"], v["set_point"] + step))
        step = round(new - v["set_point"], 6)
        if abs(step) < 1e-6:
            return ("held", "rate_limit")
        if model:
            self._rate(f"sp:{key}", win, abs(step))
        nv = dict(v, set_point=round(new, 4))
        return ("clipped", "rate_limit", nv, round(step, 4)) if abs(step) + 1e-9 < abs(delta) else ("applied", None, nv, None)

    def _interest(self, p, cur, evs, now_ms):
        R, op, key = self.rules, p["op"], p["key"]
        model = p["proposer"]["kind"] == "model"
        if model and not subject_ok(key):
            return ("rejected", "refused_subject")
        if model and not any(key.lower() in [t.lower() for t in (e.get("topics") or [])] for e in evs):
            return ("rejected", "refused_subject: not in the cited episodes")
        week = self._week(now_ms)
        if op == "retire":
            if not cur:
                return ("rejected", "no_item")
            return ("applied", None, dict(cur["value"], status="dormant"), None)
        if op == "create" and not cur:
            why = p.get("proposed_value") if isinstance(p.get("proposed_value"), str) else (p.get("why") or key)
            v = {"strength": 0.1, "status": "budding", "why": why[:300], "last_engaged_ms": now_ms}
            return ("applied", None, v, None, {"evidence": list(p.get("evidence") or [])})
        if not cur:
            return ("rejected", "no_item")
        v = dict(cur["value"])
        delta = float(p.get("delta") or (0.05 if op in ("create", "strengthen") else 0.0))
        if op == "decay":   # runtime only
            if model:
                return ("rejected", "runtime_only")
            s = round(v["strength"] * 0.5 ** (7 / R["interest_half_life_days"]), 4)
            st = v["status"]
            if st in ("active", "fading") and s < R["interest_dormant"]:
                st = "dormant"
            elif st == "active" and s < R["interest_fading"]:
                st = "fading"
            elif st == "budding" and s < R["interest_dormant"]:
                st = "dormant"
            return ("applied", None, dict(v, strength=s, status=st), None, {"evidence": cur.get("evidence", [])})
        if op == "weaken":
            delta = -abs(delta)
        cap = R["interest_up_week"] if delta > 0 else R["interest_down_week"]
        used = self._rate(f"int:{key}:{'up' if delta > 0 else 'down'}", week) if model else 0.0
        step = math.copysign(min(abs(delta), max(0.0, cap - used)), delta)
        if abs(step) < 1e-6:
            return ("held", "rate_limit")
        if model:
            self._rate(f"int:{key}:{'up' if delta > 0 else 'down'}", week, abs(step))
        s = round(min(1.0, max(0.0, v["strength"] + step)), 4)
        ev = list(dict.fromkeys(list(cur.get("evidence", [])) + list(p.get("evidence") or [])))[-50:]
        st = v["status"]
        if delta > 0:
            v["last_engaged_ms"] = now_ms
            if st in ("fading", "dormant"):
                st = "budding" if s < R["interest_activate_strength"] else "active"
            if st == "budding" and s >= R["interest_activate_strength"]:
                all_ev = self._ev(ev) or []
                days = {e["day"] for e in all_ev}
                if len(all_ev) >= R["interest_activate_episodes"] and len(days) >= R["interest_activate_days"] and \
                        self._max_share(all_ev) <= R["single_source"] and \
                        self._rate("int:activations", week) < R["interest_new_active_week"]:
                    st = "active"
                    self._rate("int:activations", week, 1)
        v.update(strength=s, status=st)
        if p.get("proposed_value") and isinstance(p["proposed_value"], str):
            v["why"] = p["proposed_value"][:300]
        clipped = abs(step) + 1e-9 < abs(delta)
        return ("clipped", "rate_limit", v, round(step, 4), {"evidence": ev}) if clipped else ("applied", None, v, None, {"evidence": ev})

    def _stance(self, p, cur, evs, now_ms):
        R, op, layer, key = self.rules, p["op"], p["layer"], p["key"]
        if op == "retire":
            if not cur:
                return ("rejected", "no_item")
            return ("applied", None, cur["value"], None, {"status": "retracted"})
        v = p.get("proposed_value")
        if not isinstance(v, dict):
            return ("rejected", "no_value")
        if layer == "belief" and not v.get("supporting"):
            return ("rejected", "unsupported_belief")
        if layer == "belief":
            # scepticism binding (policy.BINDINGS): support weight needed grows with scepticism; a claim without
            # evidence counts half, one source counts once. Direct experience (no claim fields) counts as evidence.
            from .policy import belief_support_needed, support_weight
            dims = {"scepticism": self.dim("scepticism") if self.get("temperament", "scepticism") else 0.5}
            sw = support_weight([dict(e, has_evidence=e.get("has_evidence", True)) for e in evs])
            if len(set(p["evidence"])) < R["belief_min_sources"] or sw < belief_support_needed(dims):
                return ("held", "threshold")
        elif len(set(p["evidence"])) < R["opinion_min_evidence"]:
            return ("held", "threshold")
        if self._max_share(evs) > R["single_source"]:
            return ("held", "single_source")
        if cur:
            last = self.state["rate"].get(f"{layer}:{key}|last", 0)
            if now_ms - last < R["opinion_revise_days"] * DAY_MS:
                return ("held", "rate_limit")
            newest_cur = max((self.evidence(e) or {}).get("day", -1) for e in cur.get("evidence", [])) if cur.get("evidence") else -1
            if not any(e["day"] > newest_cur for e in evs):
                return ("held", "threshold: no newer evidence")
        elif layer == "opinion":
            v = dict(v, confidence=min(v.get("confidence", 0.5), R["opinion_first_confidence"]))
        self.state["rate"][f"{layer}:{key}|last"] = now_ms
        return ("applied", None, v, None)

    def _owner_op(self, p, cur, now_ms):
        op = p["op"]
        if op in ("lock", "unlock"):
            if not cur:
                return ("rejected", "no_item")
            return ("applied", None, cur["value"], None, {"lock": op == "lock"})
        if op == "revert":
            target = p.get("proposed_value")      # the change_id to revert
            ch = next((c for c in self.changes if c["change_id"] == target), None)
            if not ch or ch.get("result_item_id") is None:
                return ("rejected", "nothing_to_revert")
            it = next(i for i in self.versions if i["item_id"] == ch["result_item_id"])
            prev = next((i for i in self.versions if i["item_id"] == it.get("supersedes")), None)
            if prev is None:
                return ("applied", None, it["value"], None, {"status": "retracted"})
            return ("applied", None, prev["value"], None)
        if op == "reset":
            first = next((i for i in self.versions if i["layer"] == p["layer"] and i["key"] == p["key"] and i["version"] == 1), None)
            if not first:
                return ("rejected", "no_item")
            return ("applied", None, first["value"], None)
        return ("rejected", "bad_op")

    # ------------------------------------------------------------------ runtime-owned upkeep
    def weekly_review(self, now_ms, signals=None):
        """Record where each dimension sits and this week's net signal per dimension (counted by the salience rules,
        not a model), update the frozen reference baselines at window ends (Q2b), then pull current toward the set
        point and decay interests. The record commits first; the upkeep runs as a reflection record, so a retry does
        nothing twice."""
        week = self._week(now_ms)
        if not any(r["week"] == week for r in self.state["reviews"]):
            self.db.execute("BEGIN")
            for k, it in self.layer("temperament").items():
                v = it["value"]
                self.state["reviews"].append({"week": week, "key": k, "gap": round(v["current"] - v["set_point"], 4)})
            self.state["reviews"] = self.state["reviews"][-9 * 26:]
            sig = self.state.setdefault("signals", [])
            for k, v in sorted((signals or {}).items()):     # a number (net count) or {"net", "n"} (valence)
                sig.append({"week": week, "key": k, **(v if isinstance(v, dict) else {"net": v})})
            self.state["signals"] = sig[-9 * 52:]
            self._baselines(week)
            self._meta("state", self.state)
            self.db.execute("COMMIT")
        rt = {"kind": "runtime", "id": "selfmodel"}

        def plan():
            out = []
            f = 1 - 0.5 ** (7 / self.rules["pull_half_life_days"])
            for k, it in self.layer("temperament").items():
                v = it["value"]
                d = round((v["set_point"] - v["current"]) * f, 4)
                if abs(d) >= 0.0005:
                    out.append({"op": "strengthen" if d > 0 else "weaken", "layer": "temperament", "key": k, "delta": d,
                                "why": "elastic pull toward set point", "proposer": rt})
            for k, it in self.layer("interest").items():
                if it["value"]["status"] != "dormant":
                    out.append({"op": "decay", "layer": "interest", "key": k, "why": "interest decay", "proposer": rt})
            return out
        return self.reflect(f"{self.entity_id}_review_w{week}", plan, now_ms)

    def _baselines(self, week):
        """Windows of W weeks. At the end of window k, its mean weekly net is compared with the reference frozen at the
        start of the window (the deviation the set-point rule reads); then the reference moves a fraction alpha
        toward that mean. Window 0 only establishes the reference: no deviation, so no set-point change."""
        R = self.rules
        W = R["baseline_window_weeks"]
        if (week + 1) % W:
            return
        base = self.state.setdefault("baselines", {})
        devs = self.state.setdefault("deviation", {})
        keys = {s["key"] for s in self.state.get("signals", [])} | set(base)
        for k in sorted(keys):
            win = [s for s in self.state["signals"] if s["key"] == k and week - W < s["week"] <= week]
            if win and all("n" in s for s in win):
                # valence: the share of the window's signals pointing up minus down. Volume-free, so an entity that
                # posts more (and so gets more reactions) in an unchanged world shows no deviation.
                unit, mean = "valence", round(sum(s["net"] for s in win) / max(1, sum(s["n"] for s in win)), 4)
            else:
                unit, mean = "count", sum(s["net"] for s in win) / W
            if k in base and base[k].get("unit", "count") != unit:
                del base[k]                                   # a unit change restarts the reference
            if k in base:
                devs[k] = {"week": week, "dev": round(mean - base[k]["ref"], 4), "mean": mean, "ref": base[k]["ref"],
                           "unit": unit}
                base[k] = {"ref": round(base[k]["ref"] + R["baseline_alpha"] * (mean - base[k]["ref"]), 4),
                           "since_week": week, "unit": unit}
            else:
                base[k] = {"ref": round(mean, 4), "since_week": week, "unit": unit}

    def retract_evidence(self, mids, now_ms, who="person"):
        """A forget request: revert every model change whose evidence lies entirely in mids (newest first)."""
        mids = set(mids)
        reverted = []
        for c in reversed(self.changes):
            if c["proposer"]["kind"] == "model" and c.get("result_item_id") and c.get("evidence") and \
                    set(c["evidence"]) <= mids:
                it = self.items.get((c["layer"], c["key"]))
                if it and it["change_id"] == c["change_id"]:
                    r = self.apply({"op": "revert", "layer": c["layer"], "key": c["key"], "proposed_value": c["change_id"],
                                    "why": "forget request", "proposer": {"kind": "person", "id": who}}, now_ms)
                    reverted.append(r)
        return reverted
