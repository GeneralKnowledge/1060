"""Pinned consumer revisions for the adapter and serve.py tests.

The tests read each consumer's code at the commit pinned in consumers.json (never a moving branch tip), with
git archive, read-only. When a pinned commit isn't in the local clone the test is skipped, unless
AISERVICE_REQUIRE_CONSUMERS=1 (set in CI), which turns that into a failure, so a green CI run can't hide skipped
integration coverage.

    python3 tests/aiservice/consumers.py --fetch    # fetch the pinned commits (what CI runs)
    python3 tests/aiservice/consumers.py --repin    # move the pins to the current branch tips (review the diff)
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PINS_FILE = HERE / "consumers.json"


def pins() -> dict:
    return {k: v for k, v in json.loads(PINS_FILE.read_text()).items() if not k.startswith("_")}


def _git(*args, **kw):
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=False, **kw)


def has_commit(rev: str) -> bool:
    return _git("cat-file", "-e", f"{rev}^{{commit}}").returncode == 0


def archive(app: str, path: str, dest: Path) -> tuple[Path, str]:
    """Extract `path` at the pinned revision of `app` into dest/app -> (dest/app/path, short rev)."""
    import pytest
    pin = pins()[app]
    rev = pin["rev"]
    if not has_commit(rev):
        msg = (f"{app}: pinned commit {rev[:10]} ({pin['branch']}) is not in this clone; "
               "run python3 tests/aiservice/consumers.py --fetch")
        if os.environ.get("AISERVICE_REQUIRE_CONSUMERS") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    r = _git("archive", "--format=tar", rev, path)
    if r.returncode != 0:
        pytest.fail(f"{app}: {path} not found at {rev[:10]}: {r.stderr.decode()[:200]}")
    out = dest / app
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
        t.extractall(out, filter="data")
    return out / path, rev[:7]


def main(argv):
    p = pins()
    if "--fetch" in argv:
        revs = sorted({v["rev"] for v in p.values() if not has_commit(v["rev"])})
        if revs:
            r = subprocess.run(["git", "-C", str(REPO), "fetch", "--no-tags", "--depth=1", "origin", *revs], check=False)
            if r.returncode:
                return r.returncode
        missing = [k for k, v in p.items() if not has_commit(v["rev"])]
        print("all pinned consumer commits present" if not missing else f"MISSING: {', '.join(missing)}")
        return 1 if missing else 0
    if "--repin" in argv:
        data = json.loads(PINS_FILE.read_text())
        for k, v in p.items():
            subprocess.run(["git", "-C", str(REPO), "fetch", "--no-tags", "origin", v["branch"]], check=True,
                           capture_output=True)
            new = _git("rev-parse", "FETCH_HEAD", text=True).stdout.strip()
            if new != v["rev"]:
                print(f"{k}: {v['rev'][:10]} -> {new[:10]}")
            data[k]["rev"] = new
        PINS_FILE.write_text(json.dumps(data, indent=2) + "\n")
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
