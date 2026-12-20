"""World History Store W1: snapshots restore exactly, the ledger is the record, queries need no loaded world."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from history_engine.people.village import unit
from history_engine.store import codec
from history_engine.store import store as W

ROOT = Path(__file__).resolve().parents[1]
A, B, END = unit(1060, 1), unit(1065, 1), unit(1067, 12)


@pytest.fixture(scope="module")
def main(tmp_path_factory):
    root = tmp_path_factory.mktemp("whs") / "main"
    st = W.Store.create(root, seed=2, every=5)
    v = W.new_village(st.manifest)
    probes: dict = {}
    w = W.run(st, v, A, END, probes={unit(1066, 5)}, probe_out=probes)
    return st, v, w, probes


def test_codec_round_trip_continues_identically():
    st = {"seed": 1, "world_seed": 1066, "pack": "england_1066"}
    v = W.new_village(st)
    v.end = unit(1061, 12)
    v.run()
    w = codec.unpack(codec.pack(v))
    assert codec.state_hash(v) == codec.state_hash(w)
    assert w.econ.roster.__self__ is w                     # shared references survive
    for x in (v, w):
        x.start, x.end = unit(1062, 1), unit(1062, 12)
        x.run()
    assert codec.state_hash(v) == codec.state_hash(w)


def test_every_record_is_written_once_with_its_changes(main):
    st, v, w, _ = main
    n = st.db.execute("SELECT COUNT(*) FROM items WHERE t='event'").fetchone()[0]
    assert n == len(v.records) == w.counts["events"]
    line = st.get(w.local[v.records[0].id])
    assert line["text"] == v.records[0].text and isinstance(line["changes"], list)
    # causes are stable ids or roots, never run-local ids
    assert not any(c.startswith("v:") for r in st.db.execute("SELECT cause FROM causes") for c in r)


def test_restore_from_snapshot_writes_the_same_ledger(main, tmp_path):
    st, *_ = main
    rep, v = W.fork(st, tmp_path / "replay", B)
    W.run(rep, v, B, END, snapshot_first=False)
    same = {y: s["lines"] for y, s in st.manifest["segments"].items() if int(y) >= 1065}
    assert {y: s["lines"] for y, s in rep.manifest["segments"].items()} == same


def test_load_any_month(main):
    st, _, _, probes = main
    (u, h), = probes.items()
    assert codec.state_hash(st.load(u)) == h


def test_life_and_trace_from_disk(main):
    st, v, w, _ = main
    p = max((q for q in v.people.values() if q.born <= A), key=lambda q: sum(
        1 for r in v.records if q.id in (r.actor, r.target)))
    st.reset_stats()
    life = st.life(p.id)
    want = {w.local[r.id] for r in v.records if p.id in (r.actor, r.target) or p.id in r.involved}
    assert want <= {x["id"] for x in life["items"]}
    assert life["identity"]["name"] == p.name and life["identity"]["spans"]
    assert st.stats()["blocks"] < st.totals()["blocks"]
    r = next(r for r in reversed(v.records) if r.kind == "decision" and r.cause)
    tr = st.trace(w.local[r.id])
    assert sorted(tr["roots"]) == sorted(w.local.get(x, x) for x in v.trace(r.id))


def test_fork_shares_the_past_and_diverges(main, tmp_path):
    st, v, *_ = main
    who = next(p.id for p in sorted(v.people.values(), key=lambda q: q.id)
               if p.alive(END) and p.away is None and 18 <= p.age(B) <= 40)
    br, bv = W.fork(st, tmp_path / "fork", B, inputs=[{"kind": "injure", "unit": B + 1, "person": who}])
    W.run(br, bv, B, END, snapshot_first=False)
    assert min(int(y) for y in br.manifest["segments"]) == 1065       # nothing before the fork is copied
    early = st.items_about(who)
    assert [i for i in br.items_about(who) if i in early]               # the shared past, read from the parent
    life = br.life(who)
    assert any("hurt in a fall" in (x.get("text") or "") for x in life["items"])
    assert br.manifest["segments"]["1065"]["lines"] != st.manifest["segments"]["1065"]["lines"]


def test_other_model_is_refused(main):
    st, *_ = main
    real = st.manifest["model"]
    st.manifest["model"] = {**real, "code": "0" * 16}
    try:
        with pytest.raises(RuntimeError):
            st.load(B)
    finally:
        st.manifest["model"] = real


def test_records_do_not_depend_on_string_hashing():
    code = ("import hashlib, json; from history_engine.store import store as W; "
            "from history_engine.people.village import unit; "
            "v = W.new_village({'seed': 1, 'world_seed': 1066, 'pack': 'england_1066'}); v.end = unit(1062, 12); v.run(); "
            "print(hashlib.sha256(json.dumps([r.__dict__ for r in v.records], default=str, sort_keys=True).encode()).hexdigest())")
    out = set()
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        out.add(subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                               check=True).stdout.strip())
    assert len(out) == 1
