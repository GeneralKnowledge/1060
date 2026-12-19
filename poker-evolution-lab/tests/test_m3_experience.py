"""M3a: experience store, provenance guard, exact replay, equivalence with the tournament runner."""
import numpy as np
import pytest

from experience import shards
from experience.db import ExperienceDB, GuardError
from experience.replay import replay_sample
from sim.play import Job, run
from tournaments.runner import TableConfig, _work

L = ["mathematical", "random", "station", "tight", "aggressive", "balanced"]


def test_job_matches_runner_and_recording_does_not_change_play():
    r = run(Job(L, 1001, 0, 3, record=[0], teacher_k=4))
    _, _, blocks, adj = _work((L, 1001, 0, 3, TableConfig(), False))
    for k in range(3):
        assert sum(h["payoffs"][0] for h in r["hands"] if h["deck"] == k) == blocks[0][k]
    plain = run(Job(L, 1001, 0, 3))
    assert [h["digest"] for h in plain["hands"]] == [h["digest"] for h in r["hands"]]
    d = r["decisions"][0]
    assert len(d["action"]) == len(d["X"]) == len(d["teacher_probs"]) > 0
    assert np.allclose(d["teacher_probs"].sum(1), 1)
    assert d["mask"][np.arange(len(d["action"])), d["action"]].all()  # recorded buckets are legal
    assert run(Job(L, 1001, 0, 3, record=[0], teacher_k=4))["result_hash"] == r["result_hash"]


def test_shard_checksum(tmp_path):
    p = str(tmp_path / "s.npz")
    sha = shards.write(p, {"action": [1, 2], "X": np.zeros((2, 34))})
    assert shards.read(p, sha)["action"].tolist() == [1, 2]
    with pytest.raises(ValueError):
        shards.read(p, "0" * 64)


def _db(tmp_path):
    db = ExperienceDB(str(tmp_path / "exp.sqlite"))
    db.register_agent("mathematical", fingerprint="5cabe30562e51f0f")
    for s in L[1:]:
        db.register_agent(s, fingerprint="fixture")
    return db


def test_guards(tmp_path):
    db = _db(tmp_path)
    train = db.add_run("train", {})
    dev = db.add_run("dev", {})
    with pytest.raises(GuardError):
        db.add_job(train, Job(L, 7, 0, 1))  # dev seed in a training run
    with pytest.raises(GuardError):
        db.add_job(dev, Job(L[:5] + ["heldout:nit"], 7, 0, 1, allow_heldout=True))
    with pytest.raises(GuardError):
        db.load("mathematical", purposes=("heldout",))
    with pytest.raises(GuardError):
        db.register_agent("mathematical", provenance="ppo")
    j1 = db.add_job(train, Job(L, 1001, 0, 2, record=[0], teacher_k=2))
    j2 = db.add_job(train, Job(L, 1001, 0, 2, record=[0, 1], teacher_k=2))
    db.store(j1, run(db.job(j1)))
    db.store(j2, run(db.job(j2)))
    assert db.load("mathematical")["provenance"] == [("mathematical", "5cabe30562e51f0f", "e1a")]
    mixed = db.load("mathematical", allow_mix=["random"])
    assert {p[2] for p in mixed["provenance"]} == {"e1a", "fixture"}


def test_mixed_teachers_refused(tmp_path):
    db = ExperienceDB(str(tmp_path / "exp.sqlite"))
    db.register_agent("mathematical", fingerprint="5cabe30562e51f0f")
    db.register_agent("random", provenance="ppo", fingerprint="x")
    for s in L[2:]:
        db.register_agent(s, fingerprint="fixture")
    run_id = db.add_run("train", {})
    j = db.add_job(run_id, Job(L, 1002, 0, 1, record=[0, 1], teacher_k=2))
    db.store(j, run(db.job(j)))
    rows = db.load("mathematical")
    assert {p[0] for p in rows["provenance"]} == {"mathematical"}
    # mixing needs an explicit allow_mix, and every row keeps its source
    mixed = db.load("mathematical", allow_mix=["random"])
    assert {p[2] for p in mixed["provenance"]} == {"e1a", "ppo"}
    assert set(mixed["row_source"]) == {"mathematical", "random"}


def test_replay_and_idempotent_store(tmp_path):
    db = _db(tmp_path)
    run_id = db.add_run("train", {})
    jobs = [db.add_job(run_id, Job(L, 1003, s, s + 2, record=[0])) for s in (0, 2)]
    for j in jobs:
        db.store(j, run(db.job(j)))
    h = db.content_hash()
    rep = replay_sample(db, 10)
    assert rep["jobs_mismatched"] == [] and rep["hands_matched"] == 24
    db.store(jobs[0], run(db.job(jobs[0])))  # storing the same result again is a no-op
    assert db.content_hash() == h
