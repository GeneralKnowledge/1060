"""M3: experience store, guards (seeds, provenance, identity, hidden cards), exact replay."""
import shutil

import numpy as np
import pytest

from experience import shards
from experience.db import ExperienceDB, GuardError
from experience.replay import replay_sample
from sim import manifest
from sim.play import Job, run
from tournaments.runner import TableConfig, _work

L = ["mathematical", "random", "station", "tight", "aggressive", "balanced"]
S = 10_001  # training-range seed


def test_job_matches_runner_and_recording_does_not_change_play():
    r = run(Job(L, S, 0, 3, record=[0], teacher_k=4))
    _, _, blocks, adj = _work((L, S, 0, 3, TableConfig(), False))
    for k in range(3):
        assert sum(h["payoffs"][0] for h in r["hands"] if h["deck"] == k) == blocks[0][k]
    plain = run(Job(L, S, 0, 3))
    assert [h["digest"] for h in plain["hands"]] == [h["digest"] for h in r["hands"]]
    d = r["decisions"][0]
    assert len(d["action"]) == len(d["X"]) == len(d["teacher_probs"]) > 0
    assert np.allclose(d["teacher_probs"].sum(1), 1)
    assert d["mask"][np.arange(len(d["action"])), d["action"]].all()
    assert run(Job(L, S, 0, 3, record=[0], teacher_k=4))["result_hash"] == r["result_hash"]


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


def _run(db, purpose="train"):
    return db.add_run(purpose, manifest.build({"test": True}, {}))


def test_seed_and_purpose_guards(tmp_path):
    db = _db(tmp_path)
    train, dev = _run(db), _run(db, "dev")
    with pytest.raises(GuardError):
        db.add_run("train", {})  # manifests are required
    with pytest.raises(GuardError):
        db.add_job(train, Job(L, 7, 0, 1))  # dev seed in a training run
    for legacy in (1000, 1201, 2050):  # seeds used for tuning/evaluation before M3
        with pytest.raises(GuardError):
            db.add_job(train, Job(L, legacy, 0, 1))
    with pytest.raises(GuardError):
        db.add_job(dev, Job(L[:5] + ["heldout:nit"], 7, 0, 1, allow_heldout=True))
    with pytest.raises(GuardError):
        db.load("mathematical", purposes=("dev",))  # evaluation data is not training data
    with pytest.raises(GuardError):
        db.register_agent("mathematical", provenance="ppo")
    with pytest.raises(ValueError):
        db.register_agent("neural:training/checkpoints/bc.npz")  # provenance is never guessed


def test_load_hides_replay_ids_and_keeps_sources(tmp_path):
    db = _db(tmp_path)
    train = _run(db)
    j = db.add_job(train, Job(L, S, 0, 2, record=[0, 1], teacher_k=2))
    db.store(j, run(db.job(j)))
    d = db.load("mathematical")
    assert not {"seed", "deck", "rotation"} & set(d)  # deck_for(seed, deck) would reveal all hole cards
    assert [p[1] for p in d["provenance"]] == ["e1a"]
    assert "seed" in db.load("mathematical", replay_ids=True)
    mixed = db.load("mathematical", allow_mix=["random"])
    assert {p[1] for p in mixed["provenance"]} == {"e1a", "fixture"}
    assert len(set(mixed["row_source"])) == 2


def test_retrained_checkpoint_is_a_new_teacher(tmp_path):
    db = _db(tmp_path)
    ck = tmp_path / "net.npz"
    shutil.copy("training/checkpoints/bc.npz", ck)
    spec = f"neural:{ck}"
    k1 = db.register_agent(spec, provenance="imitation", fingerprint="a")
    shutil.copy("training/checkpoints/ppo_cloud_it115.npz", ck)  # same path, new weights
    k2 = db.register_agent(spec, provenance="ppo", fingerprint="b")
    assert k1 != k2


def test_replay_and_idempotent_store(tmp_path):
    db = _db(tmp_path)
    run_id = _run(db)
    jobs = [db.add_job(run_id, Job(L, S + 2, s, s + 2, record=[0])) for s in (0, 2)]
    for j in jobs:
        db.store(j, run(db.job(j)))
    h = db.content_hash()
    rep = replay_sample(db, 10)
    assert rep["jobs_mismatched"] == [] and rep["hands_matched"] == 24
    db.store(jobs[0], run(db.job(jobs[0])))
    assert db.content_hash() == h
