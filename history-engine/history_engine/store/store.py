"""The World History Store, first version (W1): record, snapshot, restore, query, branch, verify.

One store directory holds one timeline of one world:

    manifest.json        model version, seed, pack, parent branch and fork month, inputs, files with hashes
    index.sqlite         items, roles, causes, local ids, identity rows and their spans, blocks
    segments/y1060.seg   one file per world-year: independently compressed blocks of JSON lines
    snapshots/u12840.bin the whole world state at the start of a month (codec.py), every `every` years

The ledger (segments) is the record. Snapshots are an optimisation: they are
checked by restoring one and re-running, which must write the same ledger.

Lines in a segment:
- "event": one village record, made self-contained: a branch-stable id, causes as stable ids, and the
  state changes it made that month (memories, relationships, resources, obligations, conditions, economy);
- "change": a state change that names a record from an earlier year;
- "econ": an economy entry that names no village record (harvest facts, signals, crews, work done).

A branch shares its parent's segments, snapshots and index for everything before the fork month and holds
only what came after. Its identity rows are copied at the fork (they are small, about 200 bytes a person).
"""

from __future__ import annotations

import contextlib
import os
import hashlib
import json
import re
import sqlite3
import time
import zlib
from pathlib import Path

from . import codec

FORMAT = "whs-w1"
BLOCK = 64                     # lines per compressed block
ENTITY = re.compile(r'"(gen:[^"]+|[a-z_]+:h\d{3}[a-z0-9]*)"')
SPANS = ("household", "occupation", "spouse", "away", "role")


def model_version() -> dict:
    """The village model name and a hash of every engine source file and content pack. A snapshot is only
    restored by the same model: other code would continue the world differently."""
    from ..people import village as V
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    files = sorted(p for p in root.rglob("*") if p.suffix in (".py", ".toml") and "store" not in p.parts
                   and "__pycache__" not in p.parts)
    for p in files:
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return {"village": V.MODEL, "code": h.hexdigest()[:16]}


def stable_id(unit: int, kind: str, what: str, actor: str | None, action: str, ordinal: int) -> str:
    key = f"{unit}|{kind}|{what}|{actor or '-'}|{action}|{ordinal}"
    return "e" + hashlib.sha1(key.encode()).hexdigest()[:16]


SCHEMA = """
CREATE TABLE IF NOT EXISTS items(id TEXT PRIMARY KEY, t TEXT, unit INT, kind TEXT, category TEXT, actor TEXT,
    target TEXT, situation TEXT, action TEXT, seg INT, blk INT);
CREATE INDEX IF NOT EXISTS items_unit ON items(unit);
CREATE TABLE IF NOT EXISTS roles(item TEXT, entity TEXT, role TEXT);
CREATE INDEX IF NOT EXISTS roles_entity ON roles(entity);
CREATE TABLE IF NOT EXISTS causes(item TEXT, cause TEXT);
CREATE INDEX IF NOT EXISTS causes_item ON causes(item);
CREATE INDEX IF NOT EXISTS causes_cause ON causes(cause);
CREATE TABLE IF NOT EXISTS localid(local TEXT PRIMARY KEY, id TEXT);
CREATE TABLE IF NOT EXISTS blocks(seg INT, blk INT, off INT, len INT, n INT, PRIMARY KEY(seg, blk));
CREATE TABLE IF NOT EXISTS people(id TEXT PRIMARY KEY, name TEXT, sex TEXT, born INT, died INT, death_cause TEXT,
    parents TEXT, origin TEXT, incomer INT, culture TEXT, first_unit INT);
CREATE TABLE IF NOT EXISTS spans(person TEXT, what TEXT, value TEXT, from_unit INT, to_unit INT);
CREATE INDEX IF NOT EXISTS spans_person ON spans(person);
CREATE INDEX IF NOT EXISTS spans_value ON spans(what, value);
"""


class Store:
    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.db = sqlite3.connect(self.root / "index.sqlite")
        self.parent = Store(self.root / self.manifest["parent"]) if self.manifest.get("parent") else None
        self.fork = self.manifest.get("fork_unit")
        self.read_stats = {"blocks": 0, "bytes": 0}
        self._cache: dict = {}

    # ---------------------------------------------------------------- creation

    @classmethod
    def create(cls, root, pack: str = "england_1066", seed: int = 1, world_seed: int = 1066, every: int = 5,
               parent: "Store | None" = None, fork_unit: int | None = None, inputs=()) -> "Store":
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        (root / "segments").mkdir(exist_ok=True)
        (root / "snapshots").mkdir(exist_ok=True)
        m = {"format": FORMAT, "model": model_version(), "pack": pack, "seed": seed, "world_seed": world_seed,
             "feed": "none", "every_years": every, "parent": None, "fork_unit": None, "inputs": list(inputs),
             "written_to": None, "segments": {}, "snapshots": {}}
        if parent is not None:
            m.update(pack=parent.manifest["pack"], seed=parent.manifest["seed"],
                     world_seed=parent.manifest["world_seed"], every_years=parent.manifest["every_years"],
                     parent=os.path.relpath(parent.root.resolve(), root.resolve()),
                     fork_unit=fork_unit)
        (root / "manifest.json").write_text(json.dumps(m, indent=1))
        db = sqlite3.connect(root / "index.sqlite")
        db.executescript(SCHEMA)
        if parent is not None:                   # identity rows as they stood at the fork
            for row in parent.db.execute("SELECT * FROM people WHERE first_unit < ?", (fork_unit,)):
                row = list(row)
                if row[4] is not None and row[4] >= fork_unit:
                    row[4], row[5] = None, ""
                db.execute("INSERT INTO people VALUES (?,?,?,?,?,?,?,?,?,?,?)", row)
            for p, w, val, a, b in parent.db.execute("SELECT * FROM spans WHERE from_unit < ?", (fork_unit,)):
                db.execute("INSERT INTO spans VALUES (?,?,?,?,?)", (p, w, val, a, None if b is None or b >= fork_unit else b))
        db.commit()
        db.close()
        return cls(root)

    def save_manifest(self):
        (self.root / "manifest.json").write_text(json.dumps(self.manifest, indent=1))

    # ---------------------------------------------------------------- reading the ledger

    def chain(self, unit: int | None = None):
        """(store, upper unit bound) pairs that hold `unit` (or every unit): this branch, then its parents
        before each fork."""
        s, bound = self, None
        while s is not None:
            if unit is None or bound is None or unit < bound:
                yield s, bound
            if s.fork is None:
                break
            bound = s.fork if bound is None else min(bound, s.fork)
            s = s.parent

    def _block(self, seg: int, blk: int) -> list[dict]:
        key = (seg, blk)
        if key in self._cache:
            return self._cache[key]
        off, ln = self.db.execute("SELECT off, len FROM blocks WHERE seg=? AND blk=?", (seg, blk)).fetchone()
        with open(self.root / "segments" / f"y{seg}.seg", "rb") as f:
            f.seek(off)
            raw = f.read(ln)
        self.read_stats["blocks"] += 1
        self.read_stats["bytes"] += ln
        lines = [json.loads(x) for x in zlib.decompress(raw).decode().splitlines()]
        self._cache[key] = lines
        return lines

    def get(self, item_id: str) -> dict | None:
        for s, bound in self.chain():
            row = s.db.execute("SELECT seg, blk, unit FROM items WHERE id=?", (item_id,)).fetchone()
            if row and (bound is None or row[2] < bound):
                for line in s._block(row[0], row[1]):
                    if line["id"] == item_id:
                        return line
        return None

    def stats(self) -> dict:
        """Read cost across the chain."""
        out = {"blocks": 0, "bytes": 0}
        for s, _ in self.chain():
            out["blocks"] += s.read_stats["blocks"]
            out["bytes"] += s.read_stats["bytes"]
        return out

    def reset_stats(self):
        for s, _ in self.chain():
            s.read_stats = {"blocks": 0, "bytes": 0}
            s._cache = {}

    def totals(self) -> dict:
        b = n = 0
        for s, bound in self.chain():
            q = "SELECT COUNT(*), SUM(len) FROM blocks" + ("" if bound is None else f" WHERE seg < {bound // 12}")
            c, ln = s.db.execute(q).fetchone()
            n += c or 0
            b += ln or 0
        return {"blocks": n, "bytes": b}

    # ---------------------------------------------------------------- restoring

    def snapshot_for(self, unit: int):
        """The latest snapshot at or before `unit` in this branch or (before the fork) its parents."""
        best = None
        for s, bound in self.chain(unit):
            for u, meta in s.manifest["snapshots"].items():
                u = int(u)
                if u <= unit and (bound is None or u <= bound) and (best is None or u > best[1]):
                    best = (s, u, meta)
        return best

    def check_model(self, allow_other: bool = False):
        now = model_version()
        if self.manifest["model"] != now and not allow_other:
            raise RuntimeError(f"store was written by model {self.manifest['model']}, this code is {now}: "
                               "restore with allow_other_model=True only into a new branch")

    def load(self, unit: int, allow_other_model: bool = False):
        """The world at the start of month `unit`: the nearest snapshot, then the simulation re-run to `unit`
        (it is deterministic, and the verifier checks it re-writes the same ledger). Returns the Village."""
        self.check_model(allow_other_model)
        s, u, meta = self.snapshot_for(unit)
        blob = (s.root / "snapshots" / meta["file"]).read_bytes()
        if hashlib.sha256(blob).hexdigest() != meta["sha256"]:
            raise RuntimeError(f"snapshot {meta['file']} does not match its manifest hash")
        v = codec.unpack(blob)
        if unit > u:
            with self.inputs_applied(upto=unit):
                v.start, v.end = u, unit - 1
                v.run()
                v.start = unit
        return v

    @contextlib.contextmanager
    def inputs_applied(self, upto: int | None = None):
        """Every recorded input of this branch and its parents (in their own periods) applied to the run."""
        from ..people import capcheck
        injure = [i for s, bound in self.chain() for i in s.manifest["inputs"]
                  if i["kind"] == "injure" and (bound is None or i["unit"] < bound)]
        if len(injure) > 1:
            raise NotImplementedError("W1 supports one recorded input per timeline")
        if injure:
            with capcheck.patched(injure=(injure[0]["unit"], injure[0]["person"])):
                yield
        else:
            yield

    # ---------------------------------------------------------------- queries

    def person(self, pid: str) -> dict | None:
        row = self.db.execute("SELECT * FROM people WHERE id=?", (pid,)).fetchone()
        if not row:
            return None
        keys = ["id", "name", "sex", "born", "died", "death_cause", "parents", "origin", "incomer", "culture",
                "first_unit"]
        out = dict(zip(keys, row))
        out["parents"] = json.loads(out["parents"])
        out["spans"] = [dict(zip(["what", "value", "from", "to"], r)) for r in self.db.execute(
            "SELECT what, value, from_unit, to_unit FROM spans WHERE person=? ORDER BY from_unit, what", (pid,))]
        return out

    def items_about(self, entity: str) -> list[str]:
        ids = []
        for s, bound in self.chain():
            q = "SELECT DISTINCT r.item, i.unit FROM roles r JOIN items i ON i.id = r.item WHERE r.entity=?"
            for iid, u in s.db.execute(q, (entity,)):
                if bound is None or u < bound:
                    ids.append((u, iid))
        return [i for _, i in sorted(set(ids))]

    def life(self, pid: str) -> dict:
        """A person's life from the index: identity row, spans, and every line they appear in."""
        ident = self.person(pid)
        items = [self.get(i) for i in self.items_about(pid)]
        kids = [r[0] for r in self.db.execute("SELECT id FROM people WHERE parents LIKE ?", (f'%"{pid}"%',))]
        return {"identity": ident, "children": kids, "items": items}

    def household(self, hid: str) -> dict:
        members = [dict(zip(["person", "from", "to"], r)) for r in self.db.execute(
            "SELECT person, from_unit, to_unit FROM spans WHERE what='household' AND value=? ORDER BY from_unit", (hid,))]
        return {"members": members, "items": [self.get(i) for i in self.items_about(hid)]}

    def trace(self, item_id: str) -> dict:
        """Walk an item's causes back to their roots through the index, reading only the lines on the chain."""
        chain, roots, todo, seen = [], [], [item_id], set()
        while todo:
            x = todo.pop()
            if x in seen:
                continue
            seen.add(x)
            line = self.get(x)
            if line is None:
                roots.append(x)
                continue
            chain.append(line)
            todo.extend(line.get("cause", []))
        return {"chain": sorted(chain, key=lambda l: l["unit"]), "roots": sorted(roots)}

    def effects(self, item_id: str) -> list[str]:
        """What later lines name this one as a cause (the reverse index)."""
        out = []
        for s, bound in self.chain():
            for iid, u in s.db.execute("SELECT c.item, i.unit FROM causes c JOIN items i ON i.id=c.item WHERE c.cause=?",
                                       (item_id,)):
                if bound is None or u < bound:
                    out.append(iid)
        return sorted(set(out))


def _common(a: Path, b: Path):
    out = []
    for x, y in zip(a.parts, b.parts):
        if x != y:
            break
        out.append(x)
    return out


class Writer:
    """Drives a Village month by month and writes everything it records into a Store."""

    def __init__(self, store: Store, v):
        self.s, self.v = store, v
        self.local: dict[str, str] = {}
        for s, bound in reversed(list(store.chain())):     # parents first, so this branch's ids win
            q = "SELECT l.local, l.id FROM localid l JOIN items i ON i.id = l.id" + ("" if bound is None else f" WHERE i.unit < {bound}")
            self.local.update(dict(s.db.execute(q)))
        self.ri, self.ci, self.ei = len(v.records), len(v.cons.ledger), len(v.econ.log)
        self.buf: list[dict] = []
        self.buf_year: int | None = None
        self.pending: dict[str, dict] = {}       # stable id -> event line still in this year's buffer
        self.open: dict = {(p, w): (val, a) for p, w, val, a in store.db.execute(
            "SELECT person, what, value, from_unit FROM spans WHERE to_unit IS NULL")}
        self.known = {r[0]: r[1] for r in store.db.execute("SELECT id, died FROM people")}
        self.counts = {"events": 0, "changes_in_record": 0, "changes_late": 0, "econ_fact": 0, "econ_none": 0}
        self.secs = {"write": 0.0, "snapshot": 0.0, "sim": 0.0}

    # ---- one month

    def month(self, u: int):
        v = self.v
        t = time.perf_counter()
        v.end = u
        v.start = u
        v.run()
        v.start = u + 1
        self.secs["sim"] += time.perf_counter() - t
        t = time.perf_counter()
        year = u // 12
        if self.buf_year is None:
            self.buf_year = year
        ords: dict = {}
        for r in v.records[self.ri:]:
            what = r.situation or r.category
            key = (r.unit, r.kind, what, r.actor, r.action)
            ords[key] = ords.get(key, 0) + 1
            sid = stable_id(r.unit, r.kind, what, r.actor, r.action, ords[key])
            self.local[r.id] = sid
            d = dict(r.__dict__)
            line = {"t": "event", "id": sid, "local": d.pop("id"), **d}
            line["cause"] = [self.local.get(c, c) for c in r.cause]
            line["cause_types"] = {self.local.get(c, c): k for c, k in r.cause_types.items()}
            line["changes"] = []
            self.buf.append(line)
            self.pending[sid] = line
            self.counts["events"] += 1
        self.ri = len(v.records)
        for k, e in enumerate(v.cons.ledger[self.ci:], self.ci):
            self._change(e, u, "cons", k)
        self.ci = len(v.cons.ledger)
        for k, e in enumerate(v.econ.log[self.ei:], self.ei):
            self._change(e, u, "econ", k)
        self.ei = len(v.econ.log)
        self._identity(u)
        if u % 12 == 11:
            self.flush()
        self.secs["write"] += time.perf_counter() - t

    def _change(self, e: dict, u: int, src: str, pos: int):
        r = e.get("record")
        sid = self.local.get(r) if isinstance(r, str) else None
        if sid and sid in self.pending:
            self.pending[sid]["changes"].append({"src": src, **e})
            self.counts["changes_in_record"] += 1
            return
        lid = f"{src}:{pos}"                  # its place in the timeline's ledger
        if isinstance(e.get("id"), str):
            self.local[e["id"]] = lid            # economy ids (signals, actions) that later entries cite
        cause = [sid] if sid else ([r] if isinstance(r, str) else [])
        for c in (e.get("causes") or []):
            c = c.get("id") if isinstance(c, dict) else c
            if isinstance(c, str):
                cause.append(self.local.get(c, c))
        if sid:
            line = {"t": "change", "id": lid, "unit": u, "record": sid, "src": src, "e": e}
            self.counts["changes_late"] += 1
        else:
            line = {"t": "econ", "id": lid, "unit": u, "src": src, "e": e}
            self.counts["econ_fact" if r else "econ_none"] += 1
        line["cause"] = list(dict.fromkeys(cause))
        self.buf.append(line)

    def _identity(self, u: int):
        db = self.s.db
        for p in self.v.people.values():
            if p.born > u:
                continue
            if p.id not in self.known:
                db.execute("INSERT INTO people VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                           (p.id, p.name, p.sex, p.born, p.died, p.death_cause, json.dumps(list(p.parents)),
                            p.origin, int(p.incomer), p.culture, u))
                self.known[p.id] = p.died
            elif self.known[p.id] != p.died:
                db.execute("UPDATE people SET died=?, death_cause=? WHERE id=?", (p.died, p.death_cause, p.id))
                self.known[p.id] = p.died
            if p.died is not None and p.died <= u:
                vals = {w: None for w in SPANS}
            else:
                vals = {w: getattr(p, w) or None for w in SPANS}
            for w, val in vals.items():
                cur = self.open.get((p.id, w))
                if (cur[0] if cur else None) == val:
                    continue
                if cur:
                    db.execute("UPDATE spans SET to_unit=? WHERE person=? AND what=? AND to_unit IS NULL", (u, p.id, w))
                    del self.open[(p.id, w)]
                if val is not None:
                    db.execute("INSERT INTO spans VALUES (?,?,?,?,NULL)", (p.id, w, str(val), u))
                    self.open[(p.id, w)] = (str(val), u)

    # ---- one year's segment

    def flush(self):
        if not self.buf:
            return
        year, db = self.buf_year, self.s.db
        path = self.s.root / "segments" / f"y{year}.seg"
        h = hashlib.sha256()
        with open(path, "wb") as f:
            off = 0
            for b in range(0, len(self.buf), BLOCK):
                lines = self.buf[b:b + BLOCK]
                raw = "\n".join(json.dumps(x, sort_keys=True, default=str) for x in lines).encode()
                h.update(raw)
                z = zlib.compress(raw, 6)
                f.write(z)
                blk = b // BLOCK
                db.execute("INSERT OR REPLACE INTO blocks VALUES (?,?,?,?,?)", (year, blk, off, len(z), len(lines)))
                off += len(z)
                for x in lines:
                    self._index(x, year, blk)
        self.s.manifest["segments"][str(year)] = {"lines": h.hexdigest(), "n": len(self.buf)}
        self.s.manifest["written_to"] = year * 12 + 11
        db.commit()
        self.s.save_manifest()
        self.buf, self.pending, self.buf_year = [], {}, None

    def _index(self, x: dict, seg: int, blk: int):
        db = self.s.db
        if x["t"] == "event":
            db.execute("INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (x["id"], "event", x["unit"], x["kind"], x["category"], x["actor"], x["target"],
                        x["situation"], x["action"], seg, blk))
            db.execute("INSERT OR REPLACE INTO localid VALUES (?,?)", (x["local"], x["id"]))
            roles = {(x["actor"], "actor"), (x["target"], "target")} | {(i, "involved") for i in x["involved"]}
            for c in x["cause"]:
                db.execute("INSERT INTO causes VALUES (?,?)", (x["id"], c))
            body = json.dumps(x["changes"])
        else:
            e = x["e"]
            if isinstance(e.get("id"), str):
                db.execute("INSERT OR REPLACE INTO localid VALUES (?,?)", (e["id"], x["id"]))
            db.execute("INSERT INTO items VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (x["id"], x["t"], x["unit"], e.get("kind"), x["src"], None, None, None, None, seg, blk))
            roles = set()
            for c in x["cause"]:
                db.execute("INSERT INTO causes VALUES (?,?)", (x["id"], c))
            body = json.dumps(e, default=str)
        roles |= {(m, "changed") for m in ENTITY.findall(body)}
        for ent, role in roles:
            if ent:
                db.execute("INSERT INTO roles VALUES (?,?,?)", (x["id"], ent, role))

    # ---- snapshots

    def snapshot(self, unit: int):
        """The whole world at the start of `unit` (call after month unit-1 is written)."""
        t = time.perf_counter()
        blob = codec.pack(self.v)
        name = f"u{unit}.bin"
        (self.s.root / "snapshots" / name).write_bytes(blob)
        self.s.manifest["snapshots"][str(unit)] = {"file": name, "sha256": hashlib.sha256(blob).hexdigest(),
                                                   "bytes": len(blob)}
        self.s.save_manifest()
        dt = time.perf_counter() - t
        self.secs["snapshot"] += dt
        return dt


def new_village(m: dict):
    from ..people.village import Village, load_pack
    return Village(load_pack(m["pack"]), m["seed"], m["world_seed"], [], domesday=None)


def run(store: Store, v, start: int, end: int, every: int | None = None, probes=(), probe_out: dict | None = None,
        snapshot_first: bool = True) -> Writer:
    """Simulate months start..end into the store, snapshotting at the start of every `every`-th year."""
    every = every or store.manifest["every_years"]
    w = Writer(store, v)
    with store.inputs_applied():
        for u in range(start, end + 1):
            if u % 12 == 0 and (u // 12) % every == 0 and (snapshot_first or u != start):
                w.snapshot(u)
            if probe_out is not None and u in probes:
                probe_out[u] = codec.state_hash(v)
            w.month(u)
    w.flush()
    return w


def fork(parent: Store, root, unit: int, inputs=()) -> tuple[Store, object]:
    """A new timeline from the parent's world at the start of `unit`. Returns the branch and its Village."""
    if unit % 12:
        raise ValueError("W1 forks at the start of a year")
    v = parent.load(unit)
    b = Store.create(root, parent=parent, fork_unit=unit, inputs=inputs)
    return b, v
