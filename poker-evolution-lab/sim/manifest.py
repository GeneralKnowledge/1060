"""Run manifests: enough to rebuild a run's data exactly."""
from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ["poker", "tournaments", "sim", "experience", "benchmark"]


def code_hash() -> str:
    h = hashlib.sha256()
    for d in CODE_DIRS:
        for p in sorted((ROOT / d).rglob("*.py")):
            h.update(str(p.relative_to(ROOT)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()[:16]


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.run(["git", "status", "--porcelain", "--", *CODE_DIRS], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout
        return bool(out.strip())
    except Exception:
        return True


def packages() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    out = {}
    for p in ("pokerkit", "phevaluator", "numpy", "open_spiel"):
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def build(config: dict, fingerprints: dict) -> dict:
    req = (ROOT / "requirements.txt").read_bytes()
    return {"git_sha": git_sha(), "git_dirty": git_dirty(), "packages": packages(), "code_hash": code_hash(),
            "requirements_hash": hashlib.sha256(req).hexdigest()[:16], "python": platform.python_version(),
            "config": config, "agent_fingerprints": fingerprints}
