"""Held-out protection: roles, explicit evaluator grants, immutable final manifests
and an append-only access audit.

Roles, from least to most protected:
  search       mutation, training, opponent fitting, tuning
  dev          development validation (may steer the lab's choices)
  dev_heldout  development held-out: checks generalisation during development;
               never used for fitting; every access is audited
  final        final confirmation: only through an immutable FinalManifest, only
               with a grant naming that manifest, a limited number of uses per
               candidate; every access is audited

There is no boolean escape hatch: access to a protected role needs a Grant that
names the evaluator and the purpose, and the AccessLog records it.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Iterable

ROLES = ("search", "dev", "dev_heldout", "final")
AUDITED = ("dev_heldout", "final")


class HeldoutAccessError(PermissionError):
    pass


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


@dataclass(frozen=True)
class FinalManifest:
    """The final-confirmation benchmark, frozen. `digest` covers everything in it."""

    name: str
    seeds: tuple
    datasets: tuple = ()          # ((name, sha256), ...)
    conditions: tuple = ()        # named strata the confirmation must report
    max_uses_per_candidate: int = 1

    @property
    def digest(self) -> str:
        return hashlib.sha256(_canon(self._body())).hexdigest()

    def _body(self):
        return {"name": self.name, "seeds": list(self.seeds), "datasets": [list(d) for d in self.datasets],
                "conditions": list(self.conditions), "max_uses_per_candidate": self.max_uses_per_candidate}

    def save(self, path: str) -> str:
        """Write once. Refuses to overwrite a different manifest at the same path."""
        body = {**self._body(), "digest": self.digest}
        if os.path.exists(path):
            old = json.load(open(path))
            if old.get("digest") != self.digest:
                raise HeldoutAccessError(f"{path} already holds manifest {old.get('digest')}; final manifests are immutable")
            return self.digest
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(body, f, indent=1, sort_keys=True)
        os.replace(tmp, path)
        os.chmod(path, 0o444)
        return self.digest

    @classmethod
    def load(cls, path: str) -> "FinalManifest":
        d = json.load(open(path))
        m = cls(d["name"], tuple(d["seeds"]), tuple(tuple(x) for x in d["datasets"]), tuple(d["conditions"]),
                d["max_uses_per_candidate"])
        if m.digest != d.get("digest"):
            raise HeldoutAccessError(f"{path}: manifest content does not match its digest (edited after freezing)")
        return m


@dataclass(frozen=True)
class Grant:
    """Permission for one evaluator to read some roles, for a stated purpose.
    A grant for `final` must name the manifest digest it is for."""

    evaluator: str
    roles: frozenset
    purpose: str
    manifest_digest: str | None = None

    def __post_init__(self):
        bad = set(self.roles) - set(ROLES)
        if bad:
            raise ValueError(f"unknown roles {sorted(bad)}")
        if "final" in self.roles and not self.manifest_digest:
            raise ValueError("a grant for final confirmation must name the FinalManifest digest")
        if not self.purpose:
            raise ValueError("a grant needs a purpose")


class AccessLog:
    """Append-only JSONL record of every audited access."""

    def __init__(self, path: str):
        self.path = path

    def append(self, rec: dict) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps({"time": time.time(), **rec}, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def records(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        return [json.loads(x) for x in open(self.path) if x.strip()]

    def uses(self, role: str, candidate, digest: str | None) -> int:
        return sum(1 for r in self.records()
                   if r["role"] == role and r.get("candidate") == candidate and r.get("manifest") == digest)


@dataclass
class SeedPlan:
    """Disjoint seed sets per role. `final` seeds come only from the FinalManifest."""

    search: Iterable = ()
    dev: Iterable = ()
    dev_heldout: Iterable = ()
    final: FinalManifest | None = None
    _sets: dict = field(init=False, repr=False)

    def __post_init__(self):
        self._sets = {"search": tuple(self.search), "dev": tuple(self.dev), "dev_heldout": tuple(self.dev_heldout),
                      "final": tuple(self.final.seeds) if self.final else ()}
        seen = {}
        for role, s in self._sets.items():
            for x in s:
                if x in seen:
                    raise ValueError(f"seed {x!r} is in both {seen[x]} and {role}")
                seen[x] = role

    def role_of(self, seed):
        for role, s in self._sets.items():
            if seed in s:
                return role
        return None

    def seeds(self, role: str, grant: Grant, log: AccessLog | None = None, candidate=None) -> tuple:
        if role not in ROLES:
            raise ValueError(f"unknown role {role}")
        if role not in grant.roles:
            raise HeldoutAccessError(f"evaluator {grant.evaluator!r} has no grant for {role} (purpose: {grant.purpose})")
        digest = None
        if role == "final":
            if self.final is None:
                raise HeldoutAccessError("no final manifest is set")
            digest = self.final.digest
            if grant.manifest_digest != digest:
                raise HeldoutAccessError("grant names a different final manifest")
            if candidate is None:
                raise HeldoutAccessError("final confirmation access must name the candidate")
        if role in AUDITED:
            if log is None:
                raise HeldoutAccessError(f"{role} access needs an AccessLog")
            if role == "final" and log.uses("final", candidate, digest) >= self.final.max_uses_per_candidate:
                raise HeldoutAccessError(f"candidate {candidate!r} already used its final confirmation")
            log.append({"evaluator": grant.evaluator, "role": role, "purpose": grant.purpose,
                        "candidate": candidate, "manifest": digest, "n": len(self._sets[role])})
        return self._sets[role]

    def check(self, role: str, seeds: Iterable) -> None:
        """For labs that receive seeds from elsewhere: every seed must belong to `role`."""
        for s in seeds:
            r = self.role_of(s)
            if r != role:
                raise HeldoutAccessError(f"seed {s!r} belongs to {r}, not {role}")
