"""A scripted brain and example runs: exercises the solver and the journal with no model and no GPU.

Every judgement normally made by Bonsai comes from a script keyed by task title, so tests and the future dashboard
have a realistic, repeatable run to show. The default script is the image-generation example from the design
discussion (2026-12-15): too-large tasks get split, missing knowledge gets a research child, a missing piece of
information gets asked, an integration fails verification and sends one child back, a wrong approach is replaced,
and one requirement hits a permission boundary and is reported instead of subdivided forever.

  python3 sim.py --root /tmp/wb [--delay 0.5] [--agents 3]   # then: python3 wb.py --root /tmp/wb show

Nothing here is a measurement: it is a scripted run, and its records say so (evaluator 'scripted')."""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from journal import Workbench  # noqa: E402
from solver import Solver  # noqa: E402


def acc(criteria, level="reviewed", *checks):
    return {"criteria": criteria, "level": level, "checks": [{"kind": k, "spec": s} for k, s in checks]}


def spec(title, criteria, level="reviewed", checks=(), size="s", deps=(), role="worker", key=None, brief=""):
    return {"title": title, "acceptance": acc(criteria, level, *checks), "size": size, "deps": list(deps),
            "role": role, "key": key or title, "brief": brief}


def ok(summary, artifacts=None, findings=(), level="reviewed"):
    return {"claim": "solved", "summary": summary, "artifacts": artifacts or {}, "findings": list(findings),
            "eval": True, "level": level}


def bad_eval(summary, diag, artifacts=None, findings=(), failed_check="meets the definition of done"):
    return {"claim": "solved", "summary": summary, "artifacts": artifacts or {}, "findings": list(findings),
            "eval": False, "failed_check": failed_check, "diag": diag}


def unsolved(summary, diag, findings=()):
    return {"claim": "unsolved", "summary": summary, "findings": list(findings), "diag": diag}


# --------------------------------------------------------------------------- the image-generation script
GOAL = "Build a working image-generation feature"
IMG = {
    GOAL: {"plan": {"reason": "five parts, each with its own definition of done", "decompose": [
        spec("Understand the existing image pipeline", "notes name the entry point, the formats and the gaps",
             key="understand"),
        spec("Identify a suitable model", "one model chosen that fits 6 GB VRAM, with its licence and speed",
             key="model"),
        spec("Implement image generation", "a backend call turns a prompt into a PNG", "verified",
             [("assert", "artifact:backend/generate.py contains def generate")], size="l",
             deps=["understand", "model"], key="impl"),
        spec("Connect the interface", "a prompt box in the UI calls the backend and shows the image", size="s",
             deps=["impl"], key="ui"),
        spec("Test the complete workflow", "an end-to-end test from prompt to displayed image passes", "verified",
             [("assert", "artifact:tests/test_e2e.py contains def test_prompt_to_image")], deps=["ui"], key="e2e"),
        spec("Publish it to the App Store", "the feature is live in the public app", size="s", key="publish"),
     ]},
     "attempts": [ok("Image generation works end to end: prompt -> backend -> UI, end-to-end test passes. "
                     "Not published to the App Store (needs the person's developer account).",
                     {"report.md": "# Image generation\n\nSee the task tree for evidence per part.\n"})],
     "on_failed": {"Publish it to the App Store": {"drop": True,
                   "reason": "not needed to have a working feature; reported as unresolved"}}},
    "Understand the existing image pipeline": {"attempts": [
        ok("Pipeline mapped", {"notes/pipeline.md": "entry: serve.py; images: none yet; gap: no generator\n"},
           ["The server has no image endpoint yet", "The UI can already show images (dashboard)"])]},
    "Identify a suitable model": {"attempts": [
        unsolved("Cannot choose without knowing which image models fit 6 GB",
                 {"kind": "missing_knowledge", "explanation": "no data on small image models' VRAM and speed",
                  "specs": [spec("Research small image models for a 6 GB GPU",
                                 "three candidates with VRAM, speed and licence, each with a source",
                                 "verified", [("source_check", "every number cites a source")], size="s")]}),
        ok("Chose a small distilled diffusion model (fits in 6 GB at 512 px)",
           findings=["Chosen model fits in 6 GB at 512x512 (source: research task)"])]},
    "Research small image models for a 6 GB GPU": {"attempts": [
        ok("Three candidates compared", {"research/models.md": "| model | VRAM | it/s | licence |\n"},
           [{"text": "Candidate A: ~3.5 GB at 512 px", "kind": "fact", "refs": ["research/models.md"]}],
           level="verified")]},
    "Implement image generation": {"attempts": [
        unsolved("Too many moving parts to do in one go",
                 {"kind": "too_large", "explanation": "API, backend and inference in one task",
                  "specs": [spec("Understand the existing image API", "the request and response shapes are written "
                                 "down", size="xs", key="api"),
                            spec("Implement backend", "generate(prompt) returns PNG bytes", "verified",
                                 [("assert", "artifact:backend/generate.py contains def generate")], size="m",
                                 deps=["api"])]}),
        ok("Backend integrated", {"backend/generate.py": "def generate(prompt):\n    return to_png(run(prep(cfg)))\n"},
           level="verified")]},
    "Understand the existing image API": {"attempts": [ok("Shapes written", {"notes/api.md": "POST /v1/images\n"})]},
    "Implement backend": {"attempts": [
        bad_eval("Wrote the backend in one file", {
            "kind": "implementation_difficulty", "explanation": "inference glue fails; isolate the failing operation",
            "specs": [spec("Create request handler", "handler returns image/png", "verified",
                           [("assert", "artifact:backend/handler.py contains image/png")], size="s", key="handler"),
                      spec("Connect model inference", "a prompt produces pixel data", "verified",
                           [("assert", "artifact:backend/infer.py contains def infer")], size="m")]},
            {"backend/generate.py": "def generate(prompt):\n    raise NotImplementedError\n"}),
        bad_eval("Integrated handler and inference", {
            "kind": "failed_verification", "explanation": "handler answers text/plain, the UI expects image/png",
            "child": "Create request handler"},
            {"backend/generate.py": "def generate(prompt):\n    ...\n"}, failed_check="content type is image/png"),
        ok("Backend integrated and checked", {"backend/generate.py": "def generate(prompt):\n    return png\n"},
           level="verified")]},
    "Create request handler": {"attempts": [
        ok("Handler written", {"backend/handler.py": "# returns image/png\ndef handle(req): ...\n"}, level="verified"),
        ok("Handler fixed: content type set explicitly",
           {"backend/handler.py": "# returns image/png\ndef handle(req):\n    return Response(png, 'image/png')\n"},
           level="verified")]},
    "Connect model inference": {"attempts": [
        unsolved("Inference glue too big to get right at once", {
            "kind": "implementation_difficulty", "explanation": "four separate steps; each can be tested alone",
            "specs": [spec("Load model configuration", "config loads and validates", size="xs", key="cfg"),
                      spec("Prepare input tensors", "tensor shapes match the model", size="xs", deps=["cfg"],
                           key="prep"),
                      spec("Execute inference", "one step runs on the GPU", size="xs", deps=["prep"], key="run"),
                      spec("Convert output to image", "output becomes a valid PNG", size="xs", deps=["run"])]}),
        ok("Inference connected", {"backend/infer.py": "def infer(prompt):\n    return to_png(run(prep(cfg)))\n"},
           level="verified")]},
    "Load model configuration": {"attempts": [ok("Config loads", {"backend/config.py": "CFG = {...}\n"})]},
    "Prepare input tensors": {"attempts": [ok("Tensors prepared", {"backend/prep.py": "def prep(cfg): ...\n"})]},
    "Execute inference": {"attempts": [ok("Inference step runs", {"backend/run.py": "def run(x): ...\n"})]},
    "Convert output to image": {"attempts": [ok("PNG written", {"backend/png.py": "def to_png(a): ...\n"})]},
    "Connect the interface": {"attempts": [
        unsolved("Which interface?", {"kind": "missing_information", "explanation": "two UIs exist",
                                      "question": "Should the prompt box go in the web dashboard or the iPhone app?"}),
        ok("Prompt box added to the web dashboard", {"ui/prompt.html": "<input id=prompt>\n"})],
        "answer": "The web dashboard (found by inspecting the project: it already displays images)."},
    "Test the complete workflow": {"attempts": [
        bad_eval("Test written against a mocked backend", {
            "kind": "wrong_approach", "explanation": "a mock proves nothing about the real pipeline",
            "approach": "drive the real backend through the HTTP endpoint"},
            {"tests/test_e2e.py": "def test_mock(): assert True\n"}),
        ok("End-to-end test passes against the real backend",
           {"tests/test_e2e.py": "def test_prompt_to_image():\n    assert post('/v1/images').ok\n"},
           level="verified")]},
    "Publish it to the App Store": {"attempts": [
        unsolved("Needs an Apple developer account and the owner's sign-off", {
            "kind": "boundary", "boundary": "permission",
            "explanation": "publishing needs the owner's paid developer account and approval; not something to "
                           "subdivide"})]},
}


class ScriptedBrain:
    def __init__(self, script, delay=0.0):
        self.script, self.delay = script, delay

    def _s(self, ctx):
        return self.script.get(ctx["title"], {})

    def _outcome(self, ctx):
        n = len(ctx["attempts"])
        atts = self._s(ctx).get("attempts") or [ok("done")]
        return atts[min(n, len(atts)) - 1]

    def define_done(self, ctx):
        return acc("the request is answered")

    def plan(self, ctx):
        return self._s(ctx).get("plan", {"attempt": "direct attempt"})

    def attempt(self, ctx, kind, approach):
        if self.delay:
            time.sleep(self.delay)
        o = self._outcome(ctx)
        return {"claim": o["claim"], "summary": o["summary"], "findings": o.get("findings", []),
                "artifacts": o.get("artifacts", {}), "tokens": (400, 120)}

    def evaluate(self, ctx, result, read):
        """Objective checks really run ('assert' specs against the workspace); the rest are scripted."""
        o = self._outcome(ctx)
        checks, objective = [], False
        for c in ctx["acceptance"]["checks"]:
            m = re.match(r"artifact:(\S+) contains (.+)", c["spec"])
            if c["kind"] == "assert" and m:
                try:
                    found = m.group(2).encode() in read(m.group(1))
                except FileNotFoundError:
                    found = False
                checks.append({"name": c["spec"], "passed": found, "kind": "assert",
                               "detail": "found" if found else "not found"})
                objective = True
            elif c["kind"] in ("test", "command", "source_check") and o.get("level") == "verified":
                checks.append({"name": c["spec"], "passed": bool(o.get("eval", True)), "kind": c["kind"],
                               "detail": "scripted"})
                objective = True
        passed = o.get("eval", True) and all(c["passed"] for c in checks)
        if not o.get("eval", True):
            checks.append({"name": o.get("failed_check", "criteria"), "passed": False, "kind": "review",
                           "detail": "scripted"})
        elif not checks:
            checks.append({"name": "criteria", "passed": True, "kind": "review", "detail": "scripted"})
        level = "verified" if objective and passed else o.get("level", "reviewed")
        if level == "verified" and not objective:
            level = "reviewed"
        return {"passed": passed, "level": level, "checks": checks, "evaluator": "scripted"}

    def diagnose(self, ctx, result, ev):
        d = dict(self._outcome(ctx).get("diag") or {"kind": "wrong_approach", "explanation": "unscripted failure",
                                                     "approach": f"another approach #{len(ctx['attempts'])}"})
        if "specs" in d:
            d["specs"] = [dict(s) for s in d["specs"]]
        if d.get("child"):
            kids = {c["title"]: c["task_id"] for c in ctx["children"]}
            d["child"] = kids[d["child"]]
        return d

    def on_failed(self, ctx, failed):
        dec = self._s(ctx).get("on_failed", {}).get(failed["title"])
        return dec or {"fail": f"needed '{failed['title']}', which failed: {failed['error']}"}

    def answer(self, ctx, question):
        return self._s(ctx).get("answer")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--delay", type=float, default=0.0, help="seconds per scripted attempt (to watch it live)")
    ap.add_argument("--agents", type=int, default=3)
    a = ap.parse_args()
    wb = Workbench(a.root)
    s = Solver(wb, ScriptedBrain(IMG, a.delay), agents=a.agents, log=print)
    run = s.solve(GOAL, acceptance=acc("a prompt entered in the UI produces an image and the end-to-end test "
                                       "passes; anything that cannot be done is reported"))
    r = wb.run(run)
    print(f"{run}: {r['state']} ({wb.verify(run)[1]}); {r['outcome_summary']}")
    if s.errors:
        print("errors:", s.errors)
        sys.exit(1)


if __name__ == "__main__":
    main()
