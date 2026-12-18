"""Objective checks that the runtime itself runs. Only these can make a result 'verified'.

A model (or a script) can say a test passed; that is a claim, not evidence. The Workbench accepts level 'verified'
only from an evaluation written by the runtime whose objective checks carry evidence from a trusted runner
(journal.TRUSTED_RUNNERS), one per objective check in the task's definition of done. This module is that runner:

  assert   "artifact:<path> contains <text>" or "artifact:<path> exists": read from the run's workspace
           (runner 'runtime_assert'). Cheap and real, but only as strong as what it asserts.
  test,    python3 arguments (e.g. "-m unittest discover -s tests" or "check.py"), run on a fresh copy of the run's
  command  workspace inside the coding-agent bubblewrap sandbox (experiments/agent/sandbox.py: no network, no home,
           limits). Passes on exit code 0 (runner 'sandbox'). If the sandbox is not available or its self-check
           fails, the check does NOT run and does not pass: there is no unsandboxed fallback.

Anything else (review, editorial, feasibility, source_check, person) is judgement, and can make a result at most
'reviewed'. source_check stays judgement until a runner can fetch and compare sources.
"""
from __future__ import annotations

import hashlib
import re
import shlex
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "agent"))
try:
    import sandbox  # noqa: E402
except ImportError:          # pragma: no cover
    sandbox = None

from journal import WorkbenchError, safe_relpath  # noqa: E402

OBJECTIVE = ("assert", "test", "command")
_sandbox_state = {}


def sandbox_ready():
    """(ok, why). Cached: the self-check runs once per process."""
    if "ok" not in _sandbox_state:
        if sandbox is None:
            _sandbox_state.update(ok=False, why="experiments/agent/sandbox.py not importable")
        else:
            try:
                ok, detail = sandbox.self_check()
            except Exception as e:   # noqa: BLE001
                ok, detail = False, repr(e)
            _sandbox_state.update(ok=ok, why="" if ok else str(detail)[:300])
    return _sandbox_state["ok"], _sandbox_state["why"]


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


# Further assert forms, registered by layers above (the Research Workbench's "artifact:<path> cites-sources").
# Each: (compiled regex over the spec, fn(ws, match) -> (passed, detail, extra evidence dict)). They run in this
# process, on files in the workspace, so they are runtime asserts like the two built-in forms.
ASSERT_HANDLERS = []


def register_assert(pattern, fn):
    rx = re.compile(pattern)
    if not any(p.pattern == rx.pattern for p, _ in ASSERT_HANDLERS):
        ASSERT_HANDLERS.append((rx, fn))


def run_assert(ws, spec):
    m = re.fullmatch(r"artifact:(\S+) (contains (.+)|exists)", spec.strip())
    if not m:
        for rx, fn in ASSERT_HANDLERS:
            hm = rx.fullmatch(spec.strip())
            if hm:
                try:
                    passed, detail, extra = fn(Path(ws), hm)
                except Exception as e:   # noqa: BLE001 - a broken checker fails the check, never passes it
                    passed, detail, extra = False, f"checker error: {e!r}"[:300], {}
                return passed, detail, {"runner": "runtime_assert", "ran": spec, **extra}
        return False, f"unsupported assert spec: {spec!r}", {"runner": "none", "ran": spec}
    path = m.group(1)
    try:
        body = (Path(ws) / safe_relpath(path)).read_bytes()
    except (FileNotFoundError, IsADirectoryError, WorkbenchError):
        return False, f"{path} not found", {"runner": "runtime_assert", "ran": spec}
    if m.group(2) == "exists":
        return True, f"{path} exists ({len(body)} B)", {"runner": "runtime_assert", "ran": spec,
                                                         "artifact_sha256": hashlib.sha256(body).hexdigest()}
    found = m.group(3).encode() in body
    return found, "found" if found else "not found", {"runner": "runtime_assert", "ran": spec,
                                                      "artifact_sha256": hashlib.sha256(body).hexdigest()}


def run_sandboxed(ws, spec, timeout=60):
    ok, why = sandbox_ready()
    if not ok:
        return False, f"not run: sandbox unavailable ({why})", {"runner": "none", "ran": spec}
    try:
        args = shlex.split(spec)
    except ValueError as e:
        return False, f"bad command spec: {e}", {"runner": "none", "ran": spec}
    src = ws
    with tempfile.TemporaryDirectory() as d:
        ws = Path(d) / "ws"
        shutil.copytree(src, ws)
        code, out = sandbox.run(str(ws), args, timeout=timeout)
    return code == 0, f"exit {code}: {out[-300:]}", {"runner": "sandbox", "ran": spec, "exit_code": code,
                                                     "output_sha256": _sha(out)}


def run_objective(wb, run_id, acceptance, timeout=60):
    """Run every objective check of a definition of done on the run's workspace. Returns check records."""
    return run_objective_dir(wb.workspace(run_id), acceptance, timeout)


def run_objective_dir(ws, acceptance, timeout=60):
    """The same checks on any workspace folder (e.g. a staged candidate during best-of-N selection)."""
    out = []
    for c in (acceptance or {}).get("checks", []):
        if c["kind"] not in OBJECTIVE:
            continue
        if c["kind"] == "assert":
            passed, detail, ev = run_assert(ws, c["spec"])
        else:
            passed, detail, ev = run_sandboxed(ws, c["spec"], timeout)
        out.append({"name": c["spec"], "kind": c["kind"], "passed": passed, "detail": detail, "evidence": ev})
    return out
