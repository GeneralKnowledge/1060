"""Provenance: run manifests and an immutable dataset registry (JSON, no database)."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def code_revision(cwd: str | None = None) -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], capture_output=True, text=True, timeout=10, cwd=cwd).stdout.strip() or None
        except Exception:
            return None
    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}


def capture(config: dict, seeds: dict, packages: list[str] = (), extra: dict | None = None, cwd=None) -> dict:
    """A run manifest: config, seeds by role, code revision, versions, machine, time.
    Hardware details beyond `platform` are the lab's business (pass them in `extra`)."""
    vers = {}
    for p in packages:
        try:
            vers[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            vers[p] = None
    return {"config": config, "seeds": seeds, "code": code_revision(cwd), "python": sys.version.split()[0],
            "packages": vers, "platform": platform.platform(), "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **(extra or {})}


class Datasets:
    """name -> (path, sha256, role). A dataset whose file changed is refused."""

    def __init__(self, path: str):
        self.path = path
        self.d = json.load(open(path)) if os.path.exists(path) else {}

    def register(self, name: str, path: str, role: str) -> str:
        from .heldout import ROLES
        if role not in ROLES:
            raise ValueError(f"unknown role {role}")
        h = sha256_file(path)
        old = self.d.get(name)
        if old and (old["sha256"] != h or old["role"] != role):
            raise RuntimeError(f"dataset {name} changed since it was registered")
        self.d[name] = {"path": os.path.abspath(path), "sha256": h, "role": role}
        json.dump(self.d, open(self.path, "w"), indent=1, sort_keys=True)
        return h

    def get(self, name: str, need_role: str | None = None) -> str:
        if name not in self.d:
            raise RuntimeError(f"dataset {name} is not registered")
        r = self.d[name]
        if need_role and r["role"] != need_role:
            raise RuntimeError(f"dataset {name} has role {r['role']}, caller needs {need_role}")
        if sha256_file(r["path"]) != r["sha256"]:
            raise RuntimeError(f"dataset {name} changed since it was registered (immutable)")
        return r["path"]
