"""Run directories and manifests: every result traceable to its inputs.

runs/<timestamp>-<name>/
    manifest.json      config, seeds, code revision, versions, hardware, ROM check
    metrics.jsonl      one line per generation (training) or episode (evaluation)
    failures.jsonl     episodes that raised, with tracebacks
    checkpoints/       neat-python checkpoints (population + RNG state)
    champions/         best genome of each generation that improved
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

LAB_ROOT = Path(__file__).resolve().parent.parent.parent
SMW_ROM_SHA1 = "6b47bb75d16514b6a476aa0c73a683a2a4c18765"  # stable-retro's rom.sha


def _run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=10, cwd=LAB_ROOT).stdout.strip() or None
    except Exception:
        return None


def code_revision() -> dict:
    rev = _run(["git", "rev-parse", "HEAD"])
    dirty = _run(["git", "status", "--porcelain", "--", "."])
    return {"commit": rev, "dirty": bool(dirty)}


def package_versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for name in ("neat-python", "stable-retro", "numpy", "opencv-python-headless", "gymnasium", "torch"):
        try:
            from importlib.metadata import version

            out[name] = version(name)
        except Exception:
            out[name] = None
    return out


def hardware() -> dict:
    hw = {"machine": platform.machine(), "system": platform.platform(), "cpus": os.cpu_count(),
          "hostname_hash": hashlib.sha256(platform.node().encode()).hexdigest()[:12]}
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    hw["cpu"] = line.split(":", 1)[1].strip()
                    break
        with open("/proc/meminfo") as fh:
            hw["mem_kb"] = int(fh.readline().split()[1])
    except OSError:
        pass
    gpu = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    hw["gpu"] = gpu
    return hw


def rom_check(game: str = "SuperMarioWorld-Snes-v0") -> dict:
    try:
        import stable_retro as retro

        path = retro.data.get_romfile_path(game, retro.data.Integrations.ALL)
        sha1 = hashlib.sha1(Path(path).read_bytes()).hexdigest()
        return {"found": True, "sha1": sha1, "matches_integration": sha1 == SMW_ROM_SHA1}
    except ImportError:
        return {"found": False, "reason": "stable-retro not installed"}
    except Exception as exc:  # noqa: BLE001
        return {"found": False, "reason": str(exc)}


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data) -> None:
    """Atomic write: a crash never leaves half a file."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True, default=str))
    os.replace(tmp, path)


class RunDir:
    def __init__(self, path):
        self.path = Path(path)
        for sub in ("checkpoints", "champions"):
            (self.path / sub).mkdir(parents=True, exist_ok=True)

    @classmethod
    def create(cls, root, name: str) -> "RunDir":
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        path = Path(root) / f"{stamp}-{name}"
        n = 1
        while path.exists():
            n += 1
            path = Path(root) / f"{stamp}-{name}-{n}"
        return cls(path)

    def write_manifest(self, config: dict, extra: dict | None = None, backend: str = "retro") -> dict:
        manifest = {
            "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": config,
            "code": code_revision(),
            "versions": package_versions(),
            "hardware": hardware(),
            "command": sys.argv,
        }
        if backend == "retro":
            manifest["rom"] = rom_check(config.get("env", {}).get("game", "SuperMarioWorld-Snes-v0"))
        manifest.update(extra or {})
        write_json(self.path / "manifest.json", manifest)
        return manifest

    def append(self, name: str, record: dict) -> None:
        with open(self.path / name, "a") as fh:
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
            fh.flush()

    def read_jsonl(self, name: str) -> list[dict]:
        p = self.path / name
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
