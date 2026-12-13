"""Personality pathways (pathway/0.1, Self Model thread, branch a2qqwr) wired into the resident.

The resident makes six kinds of decision only through these calls, each at a decision point the *world* names
(sim.world_points builds the list from the event log, never from the resident):

  reading       a feed of things to read arrived            -> which items it reads (fixed budget)
  belief        evidence on a subject arrived today          -> does what it read become a belief (Self Model)
  agenda        an idle slot came                            -> which pursuit it works on, or waits; what it drops
  challenge     someone stated a view on a subject           -> does it disagree (only with evidence, always cited)
  revision      someone pushed back on its view              -> does it change its view
  verification  the speaker wrote something it may post      -> assert, hedge, or verify (never assert an
                                                                ungrounded memory)

Then `conform(log, dims, sm, expected=world points)` replays the log: every decision follows from its inputs and
every world point has exactly one record. The speaker only phrases a decision that was already made.

Load with `attach(resident, "<path to experiments/entity>")`. Stdlib only on our side.
"""
from __future__ import annotations

import importlib
import sys

T0_MS = 1_765_584_000_000      # sim second 0 (same epoch as the entity lab)


class Pathways:
    def __init__(self, entity_dir: str, config: str = "thoughtful_human", seed: int = 0, dims: dict | None = None):
        if entity_dir not in sys.path:
            sys.path.insert(0, entity_dir)
        sm_mod = importlib.import_module("selfmodel")
        self.PW = importlib.import_module("selfmodel.pathways")
        dmod = importlib.import_module("selfmodel.dims")
        EpisodeLog = importlib.import_module("selfmodel.episodes").EpisodeLog
        self.ep = EpisodeLog(T0_MS, app="sharedchat")
        if dims:                                   # an explicit profile (tests): registered like the lab does
            name = "_resident_probe"
            dmod.CONFIGURATIONS[name] = ({k: dims[k] for k in dmod.DIMENSIONS}, "probe", 0.25, "broad")
            try:
                seed_it = sm_mod.seed_items(name, "resident", T0_MS)
            finally:
                del dmod.CONFIGURATIONS[name]
        else:
            seed_it = sm_mod.seed_items(config, "resident", T0_MS)
        self.sm = sm_mod.SelfModel.create("ent_resident", seed_it, T0_MS, evidence=self.ep.get)
        self.dims = {k: self.sm.dim(k) for k in dmod.DIMENSIONS}
        self.seed, self.config = seed, config
        self.log: list[dict] = []
        self.n = 0
        self.claim_ep: dict[str, str] = {}     # source id -> episode id of the claim it read

    @staticmethod
    def ms(t):
        return T0_MS + int(t * 1000)

    def call(self, pathway: str, point_id: str, **req) -> dict:
        self.n += 1
        req = {"decision_id": f"dec_{pathway[:3]}_{self.n:05d}", "point_id": point_id, **req}
        if pathway == "belief":
            rec = self.PW.belief(self.sm, req, self.seed)
        else:
            rec = getattr(self.PW, pathway)(self.dims, req, self.seed)
        self.log.append(rec)
        return rec["decision"]

    def read_claim(self, t, src_id, src, reliability, claim, topic):
        """A claim it chose to read becomes an episode (who said it, with or without evidence)."""
        if src_id not in self.claim_ep:
            self.claim_ep[src_id] = self.ep.add(int(t // 86400), "claim", [src], "feed", [topic], ref=src_id,
                                                t_s=t, text=claim, source=src, has_evidence=reliability >= 0.6)
        return self.claim_ep[src_id]

    def belief_of(self, topic):
        it = self.sm.get("belief", topic)
        return it["value"] if it else None

    def unverified_posts(self, posted):
        """Independent of the engine log: every visible post the platform received is either a system message
        (audit log, owner-command reply: fixed templates, not its voice) or carries the nonce of a request whose
        completion went through verification. Returns the posts that are neither."""
        verified = {(r.get("inputs") or {}).get("point_id") for r in self.log if r["pathway"] == "verification"}
        return [p for p in posted if p["kind"] in ("say", "welcome", "publish_rules") and p.get("text")
                and not p.get("system") and f"pt_{p.get('nonce')}" not in verified]

    def conform(self, expected):
        return self.PW.conform(self.log, self.dims, self.sm, expected=expected)


def attach(resident, entity_dir: str, config: str = "thoughtful_human", dims: dict | None = None):
    resident.pw = Pathways(entity_dir, config, seed=resident.seed, dims=dims)
    return resident.pw
