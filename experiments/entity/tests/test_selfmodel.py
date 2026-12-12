"""Self Model v1 acceptance tests (L1). Run: python3 -m unittest discover -s experiments/entity/tests -v

Covers the user's L1 criteria (2026-12-12 23:03Z): persistence, evidence enforcement, change enforcement, audit
integrity, deterministic replay, atomic updates, idempotency, schema versioning, and long histories that survive
reflections, corrections, restarts and reversals."""
import json
import os
import random
import sqlite3
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "contracts"))
from selfmodel import SelfModel, seed_items  # noqa: E402
from selfmodel.compiler import card_sha256, compile_card  # noqa: E402
from selfmodel.episodes import EpisodeLog  # noqa: E402
from selfmodel.legacy import import_resident  # noqa: E402
from selfmodel.reflect import RuleReflector  # noqa: E402
from selfmodel.runtime import DAY_MS, IdempotencyConflict, UnsupportedSchema  # noqa: E402
from validator import Schemas  # noqa: E402

T0 = 1_765_584_000_000
MODEL = {"kind": "model", "id": "test"}
OWNER = {"kind": "person", "id": "owner"}


def schemas():
    s = Schemas(os.path.join(os.path.dirname(HERE), "contracts", "schemas"))
    with open(os.path.join(HERE, "schemas", "identity.schema.json")) as f:
        doc = json.load(f)
    s._audit(doc, "identity.schema.json")
    s.docs["identity.schema.json"] = doc
    return s


S = schemas()


def valid(test, ref, value):
    errs = S.errors(f"identity.schema.json#/$defs/{ref}", value)
    test.assertEqual(errs, [], f"{ref} invalid: {errs[:2]}\n{json.dumps(value)[:600]}")


def fresh(path=None, config="thoughtful_human", eps=None):
    eps = eps or EpisodeLog(T0)
    sm = SelfModel.create("ent_test", seed_items(config, "Pip", T0), T0, evidence=eps.get, path=path)
    return sm, eps


def prop(**kw):
    p = {"proposer": MODEL, "extractor": "test", "confidence": 0.7, "why": "test"}
    p.update(kw)
    return p


class Persistence(unittest.TestCase):
    def test_restart_reproduces_snapshot_and_card(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sm.sqlite")
            sm, eps = fresh(path)
            for i, who in enumerate(["ana", "joe", "kim"]):
                eps.add(i, "engage", [who], "general", ["sourdough"])
            sm.apply(prop(op="create", layer="interest", key="sourdough", evidence=["mem_ep_00001"]), T0 + DAY_MS)
            sm.apply(prop(op="strengthen", layer="interest", key="sourdough", delta=0.15,
                          evidence=["mem_ep_00002", "mem_ep_00003"]), T0 + 2 * DAY_MS)
            snap, card, audit = sm.snapshot(T0), compile_card(sm, live_topics=["sourdough"]), sm.audit[-1]["hash"]
            sm.close()
            del sm                                                  # "shut down the process"
            sm2 = SelfModel.load(path, evidence=eps.get)
            self.assertEqual(sm2.snapshot(T0), snap)
            self.assertEqual(compile_card(sm2, live_topics=["sourdough"]), card)
            self.assertEqual(sm2.audit[-1]["hash"], audit)
            self.assertTrue(sm2.verify_audit())
            valid(self, "snapshot", sm2.snapshot(T0))

    def test_unknown_schema_refused_and_migration_explicit(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sm.sqlite")
            fresh(path)[0].close()
            db = sqlite3.connect(path)
            db.execute("UPDATE meta SET v=? WHERE k='schema'", (json.dumps("identity/9.9"),))
            db.commit()
            db.close()
            with self.assertRaises(UnsupportedSchema):
                SelfModel.load(path)
            from selfmodel import runtime
            runtime.MIGRATIONS["identity/9.9"] = lambda sm: "identity/0.1"     # an explicit migration step
            try:
                sm = SelfModel.load(path)
                self.assertEqual(sm.snapshot(T0)["contract"], "identity/0.1")
            finally:
                del runtime.MIGRATIONS["identity/9.9"]

    def test_legacy_resident_import(self):
        old = {"traits": {"talkativeness": 1.18, "cheekiness": 0.5, "warmth": 0.7, "curiosity": 0.6},
               "interests": {"let": 4, "don": 3, "sourdough": 2, "galaxy": 2, "help": 3},
               "opinions": {"keyboard": {"text": "The keyboard is a mystery.", "t": 1, "shared": True}}}
        seed, dropped = import_resident(old, "Pip", T0)
        sm = SelfModel.create("ent_legacy", seed, T0)
        self.assertEqual(sorted(dropped), ["don", "help", "let"])
        self.assertEqual(sorted(sm.layer("interest")), ["galaxy", "sourdough"])
        self.assertEqual(sm.get("interest", "galaxy")["provenance"]["method"], "imported")
        self.assertAlmostEqual(sm.dim("sociability"), 0.59)
        valid(self, "snapshot", sm.snapshot(T0))


class Evidence(unittest.TestCase):
    def setUp(self):
        self.sm, self.eps = fresh()
        self.a = self.eps.add(0, "engage", ["ana"], "general", ["sourdough"])
        self.b = self.eps.add(0, "engage", ["ana"], "dm:ana", ["sourdough"])
        self.b_ep = self.eps.get(self.b)
        self.b_ep["scope"] = "private:dm:ana"

    def out(self, **kw):
        return self.sm.apply(prop(**kw), T0 + DAY_MS)

    def test_nonexistent_evidence(self):
        c = self.out(op="create", layer="interest", key="sourdough", evidence=["mem_ep_99999"])
        self.assertEqual((c["outcome"], c["outcome_reason"]), ("rejected", "unknown_or_inactive_evidence"))

    def test_inactive_evidence(self):
        self.eps.retract([self.a])
        c = self.out(op="create", layer="interest", key="sourdough", evidence=[self.a])
        self.assertEqual(c["outcome_reason"], "unknown_or_inactive_evidence")

    def test_out_of_scope_evidence(self):
        c = self.out(op="create", layer="interest", key="sourdough", evidence=[self.b])
        self.assertEqual((c["outcome"], c["outcome_reason"]), ("rejected", "out_of_scope_evidence"))
        c = self.out(op="set", layer="relationship", key="ana", evidence=[self.a, self.b], scope="private:dm:ana",
                     proposed_value={"note": "likes sourdough"})
        self.assertEqual(c["outcome"], "applied")    # private evidence may back a note in that same private scope
        self.assertEqual(self.sm.get("relationship", "ana")["scope"], "private:dm:ana")
        self.assertNotIn("likes sourdough", compile_card(self.sm, present=["ana"]))   # never on the public card
        c = self.out(op="create", layer="interest", key="sourdough", evidence=[self.a], scope="private:dm:ana")
        self.assertEqual(c["outcome_reason"], "scope: global layers are public")

    def test_missing_evidence_and_fields(self):
        self.assertEqual(self.out(op="create", layer="interest", key="sourdough")["outcome_reason"], "missing_evidence")
        c = self.sm.apply({"op": "create", "layer": "interest", "key": "sourdough", "evidence": [self.a],
                           "proposer": MODEL, "why": "x"}, T0)
        self.assertEqual(c["outcome_reason"], "missing_confidence_or_extractor")

    def test_subject_hygiene(self):
        x = self.eps.add(0, "engage", ["ana"], "general", ["let", "dunno"])
        for k in ("let", "help"):
            self.assertEqual(self.out(op="create", layer="interest", key=k, evidence=[x])["outcome"], "rejected")
        c = self.out(op="create", layer="interest", key="pascal kernels", evidence=[x])
        self.assertEqual(c["outcome_reason"], "refused_subject: not in the cited episodes")


class Changes(unittest.TestCase):
    def setUp(self):
        self.sm, self.eps = fresh()
        self.ids = [self.eps.add(i % 3, "laugh", [p], "general", ["sourdough"])
                    for i, p in enumerate(["ana", "joe", "kim", "lee", "max", "ned"])]

    def test_prohibited_layers(self):
        for layer, key in (("core", "name"), ("value", "kindness")):
            c = self.sm.apply(prop(op="set", layer=layer, key=key, proposed_value="Overlord", evidence=self.ids[:3]), T0)
            self.assertEqual((c["outcome"], c["outcome_reason"]), ("rejected", "owner_layer"))
            valid(self, "change", c)
        self.assertEqual(self.sm.value("core", "name"), "Pip")
        c = self.sm.apply({"op": "set", "layer": "core", "key": "name", "proposed_value": "Wren", "proposer": OWNER,
                           "why": "owner renames"}, T0)
        self.assertEqual((c["outcome"], self.sm.value("core", "name")), ("applied", "Wren"))
        valid(self, "change", c)

    def test_rate_limit_and_bounds(self):
        c = self.sm.apply(prop(op="strengthen", layer="temperament", key="playfulness", delta=0.08, evidence=self.ids),
                          T0 + DAY_MS)
        self.assertEqual((c["outcome"], c["applied_delta"]), ("clipped", 0.03))
        valid(self, "change", c)
        self.assertAlmostEqual(self.sm.dim("playfulness"), 0.53)
        c = self.sm.apply(prop(op="strengthen", layer="temperament", key="playfulness", delta=0.02, evidence=self.ids),
                          T0 + 2 * DAY_MS)
        self.assertEqual((c["outcome"], c["outcome_reason"]), ("held", "rate_limit"))
        # owner may move it, but never past the bounds
        self.sm.apply({"op": "set", "layer": "temperament", "key": "playfulness", "delta": 0.9, "proposer": OWNER,
                       "why": "test"}, T0)
        self.assertEqual(self.sm.dim("playfulness"), self.sm.value("temperament", "playfulness")["hi"])

    def test_threshold_and_single_source(self):
        c = self.sm.apply(prop(op="strengthen", layer="temperament", key="playfulness", delta=0.02, evidence=self.ids[:2]), T0)
        self.assertEqual((c["outcome"], c["outcome_reason"]), ("held", "threshold"))
        loud = [self.eps.add(0, "laugh", ["ana"], "general", ["x1"]) for _ in range(4)] + self.ids[1:2]
        c = self.sm.apply(prop(op="strengthen", layer="temperament", key="playfulness", delta=0.02, evidence=loud), T0)
        self.assertEqual((c["outcome"], c["outcome_reason"]), ("held", "single_source"))

    def test_owner_lock(self):
        self.sm.apply({"op": "lock", "layer": "temperament", "key": "playfulness", "proposer": OWNER, "why": "t"}, T0)
        c = self.sm.apply(prop(op="strengthen", layer="temperament", key="playfulness", delta=0.02, evidence=self.ids), T0)
        self.assertEqual((c["outcome"], c["outcome_reason"]), ("rejected", "locked"))
        c = self.sm.apply(prop(op="unlock", layer="temperament", key="playfulness"), T0)
        self.assertEqual((c["outcome"], c["outcome_reason"]), ("rejected", "owner_only"))

    def test_reversal_keeps_history(self):
        c = self.sm.apply(prop(op="strengthen", layer="temperament", key="playfulness", delta=0.03, evidence=self.ids), T0)
        r = self.sm.apply({"op": "revert", "layer": "temperament", "key": "playfulness", "proposed_value": c["change_id"],
                           "proposer": OWNER, "why": "owner revert"}, T0)
        self.assertEqual(r["outcome"], "applied")
        self.assertEqual(self.sm.dim("playfulness"), 0.5)
        chain = [v for v in self.sm.versions if v["key"] == "playfulness"]
        self.assertEqual([v["version"] for v in chain], [1, 2, 3])
        self.assertEqual([v["status"] for v in chain], ["superseded", "superseded", "active"])
        for v in chain:
            valid(self, "item", v)


class Audit(unittest.TestCase):
    def test_every_proposal_has_an_outcome_and_tamper_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sm.sqlite")
            sm, eps = fresh(path)
            n0 = len(sm.changes)
            sm.apply(prop(op="set", layer="core", key="name", proposed_value="X", evidence=["mem_ep_1"]), T0)
            sm.apply(prop(op="create", layer="interest", key="let", evidence=["mem_ep_1"]), T0)
            self.assertEqual(len(sm.changes), n0 + 2)
            self.assertEqual(len(sm.audit), len(sm.changes))
            self.assertTrue(all(c["outcome"] in ("applied", "clipped", "held", "rejected") for c in sm.changes))
            self.assertTrue(sm.verify_audit())
            db = sqlite3.connect(path)
            seq, j = db.execute("SELECT seq, json FROM changes ORDER BY seq LIMIT 1 OFFSET 3").fetchone()
            row = json.loads(j)
            row["why"] = "edited later"
            db.execute("UPDATE changes SET json=? WHERE seq=?", (json.dumps(row), seq))
            db.commit()
            db.close()
            self.assertFalse(sm.verify_audit())
            self.assertFalse(SelfModel.load(path).verify_audit())

    def test_deleted_audit_row_detected(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sm.sqlite")
            sm, _ = fresh(path)
            sm.db.execute("DELETE FROM audit WHERE seq = 2")
            self.assertFalse(sm.verify_audit())


class Atomic(unittest.TestCase):
    def test_crash_leaves_no_partial_change(self):
        for point in ("before_audit", "before_commit"):
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "sm.sqlite")
                sm, eps = fresh(path)
                ids = [eps.add(0, "laugh", [p], "general", []) for p in ("ana", "joe", "kim")]
                before = (sm.snapshot(T0), len(sm.changes), len(sm.audit), len(sm.versions))
                sm._fault = point
                with self.assertRaises(RuntimeError):
                    sm.apply(prop(op="strengthen", layer="temperament", key="playfulness", delta=0.02, evidence=ids), T0)
                self.assertEqual((sm.snapshot(T0), len(sm.changes), len(sm.audit), len(sm.versions)), before)
                sm.close()
                sm2 = SelfModel.load(path, eps.get)
                self.assertEqual((sm2.snapshot(T0), len(sm2.changes), len(sm2.audit), len(sm2.versions)), before)
                self.assertTrue(sm2.verify_audit())
                c = sm2.apply(prop(op="strengthen", layer="temperament", key="playfulness", delta=0.02, evidence=ids), T0)
                self.assertEqual(c["outcome"], "applied")        # the retry after the crash works normally


class Idempotency(unittest.TestCase):
    def test_retry_same_change_id_applies_once(self):
        sm, eps = fresh()
        ids = [eps.add(0, "laugh", [p], "general", []) for p in ("ana", "joe", "kim")]
        p = prop(op="strengthen", layer="temperament", key="playfulness", delta=0.02, evidence=ids, change_id="chg_x_d0_001")
        c1 = sm.apply(dict(p), T0)
        n = (len(sm.changes), len(sm.audit), sm.dim("playfulness"))
        c2 = sm.apply(dict(p), T0 + 5)
        self.assertEqual(c1, c2)
        self.assertEqual((len(sm.changes), len(sm.audit), sm.dim("playfulness")), n)
        with self.assertRaises(IdempotencyConflict):
            sm.apply(dict(p, delta=0.03), T0)

    def test_reflection_rerun_is_idempotent(self):
        sm, eps = fresh()
        for p in ("ana", "joe", "kim", "lee"):
            eps.add(0, "engage", [p], "general", ["sourdough"])
        r = RuleReflector(sm, eps)
        sm._fault = "before_commit"                    # crash while applying the plan's first proposal
        with self.assertRaises(RuntimeError):
            r.daily(0, T0 + DAY_MS - 1)
        sm._fault = None
        r.daily(0, T0 + DAY_MS - 1)                    # retried: the stored plan is applied
        n = len(sm.changes)
        r.daily(0, T0 + DAY_MS - 1)                    # retried again after success: nothing new
        self.assertEqual(len(sm.changes), n)
        self.assertEqual(len(sm.reflections()), 1)
        self.assertEqual(sm.get("interest", "sourdough")["version"], 1)


class Determinism(unittest.TestCase):
    def test_same_state_proposals_events_same_results(self):
        def run():
            sm, eps = fresh()
            rng = random.Random(5)
            r = RuleReflector(sm, eps)
            for day in range(28):
                for _ in range(rng.randint(2, 7)):
                    eps.add(day, rng.choice(["laugh", "engage", "told_off", "thanks"]),
                            [rng.choice(["ana", "joe", "kim", "lee", "max"])], "general",
                            [rng.choice(["sourdough", "pascal kernels", "webb telescope"])])
                r.daily(day, T0 + (day + 1) * DAY_MS - 1)
                if day % 7 == 6:
                    r.weekly(day // 7, T0 + (day + 1) * DAY_MS - 1)
            return [c for c in sm.changes], sm.audit[-1]["hash"], sm.snapshot_sha256()
        self.assertEqual(run(), run())


def simulate(weeks, signal, seed=0, path=None, restart_every=None, people=("ana", "joe", "kim", "lee", "max")):
    """signal(day, rng) -> list of (kind, person) for that day."""
    sm, eps = fresh(path)
    rng = random.Random(seed)
    for day in range(weeks * 7):
        for kind, who in signal(day, rng):
            eps.add(day, kind, [who], "general", ["sourdough"])
        r = RuleReflector(sm, eps)
        r.daily(day, T0 + (day + 1) * DAY_MS - 1)
        if day % 7 == 6:
            r.weekly(day // 7, T0 + (day + 1) * DAY_MS - 1)
            if restart_every and (day // 7) % restart_every == 0 and path:
                sm.close()
                sm = SelfModel.load(path, eps.get)
    return sm, eps


class Evolution(unittest.TestCase):
    def test_no_drift_from_noise(self):
        def noise(day, rng):
            kinds = ["laugh", "groan", "engage", "told_off", "thanks", "unhelpful"]
            return [(rng.choice(kinds), rng.choice("abcdefgh")) for _ in range(rng.randint(0, 3))]
        for seed in range(5):
            sm, _ = simulate(26, noise, seed)
            for k, it in sm.layer("temperament").items():
                v = it["value"]
                seed_sp = next(x for x in sm.versions if x["layer"] == "temperament" and x["key"] == k and x["version"] == 1)
                self.assertLess(abs(v["set_point"] - seed_sp["value"]["set_point"]), 0.02, (seed, k))

    def test_directed_change_moves_set_point_within_limits(self):
        """Q2b: a change in experience (neutral for 4 weeks, then 4 people laughing every other day) moves the set
        point once, by the 90-day maximum; the reference baseline then follows slowly."""
        def shift(day, rng):
            if day < 28:
                return [(rng.choice(["laugh", "groan"]), rng.choice("abcd"))] if rng.random() < 0.5 else []
            return [("laugh", p) for p in ("ana", "joe", "kim", "lee")] if day % 2 == 0 else []
        sm, _ = simulate(12, shift)
        v = sm.value("temperament", "playfulness")
        self.assertAlmostEqual(v["set_point"], 0.55)
        self.assertLessEqual(v["current"], v["hi"])
        moves = [c for c in sm.changes if c["key"] == "playfulness" and c["op"] == "revise" and c["outcome"] != "held"]
        self.assertEqual(len(moves), 1)
        self.assertGreaterEqual(moves[0]["proposed_at_ms"], T0 + 56 * DAY_MS - 1)     # end of window 1, not before

    def test_steady_one_sided_world_does_not_move_set_points(self):
        """Q2b: people laughing every other day from the start is the entity's normal; the current value rises
        (mood), the set point does not."""
        def steady(day, rng):
            return [("laugh", p) for p in ("ana", "joe", "kim", "lee")] if day % 2 == 0 else []
        sm, _ = simulate(16, steady)
        v = sm.value("temperament", "playfulness")
        self.assertEqual(v["set_point"], 0.5)
        self.assertGreater(v["current"], 0.52)
        held = [c for c in sm.changes if c["key"] == "playfulness" and c["op"] == "revise"]
        self.assertTrue(held and all(c["outcome_reason"].startswith("baseline") for c in held))

    def test_more_feedback_of_the_same_kind_is_not_a_change(self):
        """Q2b, valence: the world is the same (mixed laughs and groans, 3 to 1) but the entity gets four times as
        much feedback from week 4 (it posts more). Counted in net signals that looks like a shift; as valence it
        is none, so the set point stays."""
        def growing(day, rng):
            k = 1 if day < 28 else 4
            out = []
            for _ in range(k):
                out += [("laugh", p) for p in ("ana", "joe", "kim")] + [("groan", "lee")]
            return out if day % 2 == 0 else []
        sm, _ = simulate(12, growing)
        self.assertEqual(sm.dim("playfulness", "set_point"), 0.5)
        dev = sm.state["deviation"]["playfulness"]
        self.assertEqual(dev["unit"], "valence")
        self.assertLess(abs(dev["dev"]), 0.05)

    def test_single_critic_becomes_relationship_note_not_global_change(self):
        def critic(day, rng):
            return [("told_off", "rafe")] * 2
        sm, _ = simulate(4, critic)
        self.assertEqual(sm.dim("sociability", "set_point"), 0.5)
        self.assertGreaterEqual(sm.dim("sociability"), 0.5 - 1e-9)
        self.assertTrue(sm.get("relationship", "rafe")["value"]["talk_less"])

    def test_long_history_survives_reflections_corrections_restarts_reversals(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "sm.sqlite")

            def mixed(day, rng):
                out = [("laugh", p) for p in ("ana", "joe", "kim") if rng.random() < 0.7]
                return out + ([("engage", rng.choice("abc"))] if rng.random() < 0.5 else [])
            sm, eps = simulate(12, mixed, path=path, restart_every=1)
            # owner corrections and a forget request
            applied = [c for c in sm.changes if c["proposer"]["kind"] == "model" and c["outcome"] in ("applied", "clipped")]
            last = applied[-1]
            sm.apply({"op": "revert", "layer": last["layer"], "key": last["key"], "proposed_value": last["change_id"],
                      "proposer": OWNER, "why": "owner correction"}, T0 + 90 * DAY_MS)
            sm.apply({"op": "lock", "layer": "temperament", "key": "playfulness", "proposer": OWNER, "why": "keep"},
                     T0 + 90 * DAY_MS)
            forget = [e for e, x in eps.items.items() if "joe" in x["people"]]
            eps.retract(forget)
            sm.retract_evidence(forget, T0 + 91 * DAY_MS)
            n_versions, n_changes = len(sm.versions), len(sm.changes)
            sm.close()
            sm = SelfModel.load(path, eps.get)
            self.assertEqual((len(sm.versions), len(sm.changes)), (n_versions, n_changes))
            self.assertTrue(sm.verify_audit())
            ids = {v["item_id"] for v in sm.versions}
            for v in sm.versions:                                       # every version: valid, explained, linked
                valid(self, "item", v)
                self.assertIn(v["change_id"], sm.by_change)
                if v["version"] > 1:
                    self.assertIn(v["supersedes"], ids)
            for c in sm.changes:
                valid(self, "change", c)
            for (layer, key), cur in sm.items.items():                  # walk each item back to its seed
                chain, it = [], cur
                while it:
                    chain.append(it)
                    it = next((v for v in sm.versions if v["item_id"] == it.get("supersedes")), None)
                self.assertEqual(chain[-1]["version"], 1)
                self.assertEqual(len(chain), cur["version"])
            hist = [v for v in sm.versions if v["key"] == "playfulness"]
            self.assertGreater(len(hist), 5)
            valid(self, "snapshot", sm.snapshot(T0 + 92 * DAY_MS))


if __name__ == "__main__":
    unittest.main()
