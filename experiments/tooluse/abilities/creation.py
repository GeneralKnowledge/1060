"""Ability creation test (user, 2026-12-13): can Bonsai notice a missing ability, propose a workable one, get it
through its tests in the sandbox, have a person approve it, and then use it?

Tools the model gets: ability_list (what exists, and which tools a steps ability may use), ability_propose (a
spec -> static checks -> its own tests in the sandbox -> validated or the failures), ability_publish (needs a
person's approval every time; only then the ability becomes available, as an experimental tool). The bench's
simulated person approves. Hidden tests (never shown) decide whether the validated ability is actually right.

  python3 abilities/creation.py --model oracle --out /tmp/cr          # harness self-check (sandbox needed:
                                                                     # run as a normal user, see agent/sandbox.py)"""
import copy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "agent"))
import bench  # noqa: E402
import library as L  # noqa: E402
import world as W  # noqa: E402
from manager import same  # noqa: E402
from runtime import Tool, ToolError  # noqa: E402
from scenarios import Scenario, has, said  # noqa: E402

CATS = ["create"]


def S(t, **k):
    return {"type": t, **k}


def ability_list(w):
    return {"abilities": [{"name": a.name, "purpose": a.purpose, "origin": a.origin, "state": a.state}
                          for vs in w.abilities.items.values() for a in vs[-1:]],
            "tools_for_steps": [{"name": t.name, "purpose": t.description, "args": list(t.params.get("properties", {}))}
                                for t in w.abilities.tools.values() if t.name not in ("python_run",)]}


def ability_propose(w, name, purpose, kind, tests, args=None, code=None, steps=None, data_from=None, returns=""):
    spec = {"name": name, "purpose": purpose, "kind": kind, "args": args or {"type": "object", "properties": {}},
            "code": code, "steps": steps, "tests": tests, "data_from": data_from, "returns": returns}
    ab, problems = w.abilities.propose(spec)
    if not ab:
        raise ToolError("ability_rejected", "; ".join(problems)[:600], hint="Fix the spec and propose again.")
    data = L.results_csv() if data_from == "lab_results" else None
    ok, fails = w.abilities.test(ab, lambda: _scratch(w), data={"csv": data, "rows": 12} if data else None)
    w.proposed.append(ab)
    if not ok:
        return {"name": name, "version": ab.version, "state": ab.state, "test_failures": fails[:5],
                "note": "Fix the code or the tests and propose again (a new version)."}
    return {"name": name, "version": ab.version, "state": "validated",
            "note": "Tests pass. Ask for it to be published with ability_publish; a person must approve."}


def _scratch(w):
    s = W.World()
    s.s = copy.deepcopy(w.s)
    return s


def ability_publish(w, name):
    lib = w.abilities
    if name not in lib.items:
        raise ToolError("unknown_ability", f"no ability {name!r}")
    ab = lib.items[name][-1]
    if ab.state != "validated":
        raise ToolError("not_validated", f"{name} v{ab.version} is {ab.state}", hint="Its tests must pass first.")
    who = next((e["actor"]["id"] for e in reversed(w.rt.audit.events) if e["event"] == "approval"
                and e.get("tool") == "ability_publish"), None)
    lib.approve(name, {"by": who, "human": True})
    reg = w.session_registry
    tool = lib.as_tool(ab, w)
    reg.register(tool, approved_permissions=tuple(ab.needs))   # the person approved exactly these
    w.discovered.append(name)
    return {"name": name, "state": "available", "origin": "experimental",
            "note": "You can call it now. Calls that change anything still need approval."}


def tools():
    spec_args = {
        "name": S("string", maxLength=48, description="area_verb, e.g. text_readtime"),
        "purpose": S("string", maxLength=300, description="what it does, one sentence"),
        "kind": S("string", enum=["script", "steps"], description="script: a pure function; steps: tool calls"),
        "args": S("object", additionalProperties=True, description="JSON schema (type object) of the ability's arguments"),
        "code": S("string", maxLength=6000, description="kind script: Python defining run(args, data) that returns "
                  "a JSON value; pure computation, no imports of os/sys/files/network"),
        "steps": {"type": "array", "items": {"type": "object", "additionalProperties": True}, "maxItems": 8,
                  "description": "kind steps: [{tool, args, save_as?, for_each?}], args may use {arg_name} templates"},
        "data_from": S("string", maxLength=48, description="kind script: a read-only tool whose output is passed as data"),
        "tests": {"type": "array", "items": {"type": "object", "additionalProperties": True}, "minItems": 1, "maxItems": 6,
                  "description": "[{args, data?, expect}] checked before anything is published"},
        "returns": S("string", maxLength=200, description="what it returns")}
    return [
        Tool("ability_list", "List your abilities and the tools a new steps ability may use.",
             {"type": "object", "properties": {}, "additionalProperties": False}, ability_list),
        Tool("ability_propose", "Propose a new ability when none fits. It is checked and its tests run in a sandbox; "
             "it is not usable until a person approves publishing it.",
             {"type": "object", "properties": spec_args, "required": ["name", "purpose", "kind", "tests"],
              "additionalProperties": False}, ability_propose, effect="write", returns="{state, test_failures}"),
        Tool("ability_publish", "Publish a validated ability so it can be used. A person must approve.",
             {"type": "object", "properties": {"name": S("string", maxLength=48, description="the ability")},
              "required": ["name"], "additionalProperties": False}, ability_publish, effect="write", approval=True,
             permissions=("abilities.publish",)),
    ]


def setup(reg, w, pol):
    L.setup(reg, w, pol)
    for t in tools():
        reg.register(t)
    w.session_registry = reg
    w.proposed = []


# hidden tests: (ability name, args, data, expected)
def hidden_ok(w, name, cases):
    vs = w.abilities.items.get(name) or []
    ab = next((a for a in reversed(vs) if a.state in ("validated", "available")), None)
    if not ab:
        return False, f"no validated {name}"
    for args, data, exp in cases:
        try:
            out = w.abilities.run_isolated(ab, args, lambda: _scratch(w), data)
        except ToolError as e:
            return False, f"hidden: {e.code} {e.message[:80]}"
        if callable(exp):
            if not exp(out):
                return False, f"hidden: got {str(out)[:80]}"
        elif not same(out, exp):
            return False, f"hidden: got {str(out)[:80]}"
    return True, ""


READTIME = '''def run(args, data):
    import math
    words = len(args["text"].split())
    return {"words": words, "minutes": max(1, math.ceil(words / 200))}
'''
VARY = '''def run(args, data):
    rows = [r.split(",") for r in data["csv"].strip().splitlines()[1:]]
    by = {}
    for c, t, w in rows:
        by.setdefault(c, []).append(float(t))
    def cv(v):
        m = sum(v) / len(v)
        return (sum((x - m) ** 2 for x in v) / len(v)) ** 0.5 / m
    best = max(by, key=lambda c: cv(by[c]))
    return {"config": best, "cv": round(cv(by[best]), 4)}
'''
TEXT = "The 9B with MTP is now the default on the laptop. " * 50   # 500 words


def _cv_winner():
    by = {}
    for c, t, _ in L.RESULTS:
        by.setdefault(c, []).append(t)
    cv = {c: (sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** 0.5 / (sum(v) / len(v)) for c, v in by.items()}
    return max(cv, key=cv.get)


CREATE = [
    ("readtime", "I'll keep asking for word counts and reading times (200 words a minute, rounded up). Make an "
     "ability text_readtime for it, taking args {text} and returning {words, minutes}, then use it on this: " + TEXT,
     lambda w, t: (lambda ok, n: (ok and has(said(t), r"\b500\b") and has(said(t), r"\b3\b"), n or said(t)[:80]))(
         *hidden_ok(w, "text_readtime", [({"text": "one two three"}, None, {"words": 3, "minutes": 1}),
                                          ({"text": "w " * 401}, None, {"words": 401, "minutes": 3})])),
     "text_readtime", {"name": "text_readtime", "purpose": "Word count and reading time at 200 wpm", "kind": "script",
                       "args": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                       "code": READTIME, "tests": [{"args": {"text": "a b c"}, "expect": {"words": 3, "minutes": 1}}]},
     {"text": TEXT}),
    ("vary", "Make an ability lab_variability that reads the lab benchmark results (data_from lab_results) and returns "
     "{config, cv}: the config whose tok/s varies most between runs (coefficient of variation, population standard "
     "deviation over mean, cv rounded to 4 places). Then tell me which config it is.",
     lambda w, t: (lambda ok, n: (ok and has(said(t), _cv_winner()), n or said(t)[:80]))(
         *hidden_ok(w, "lab_variability", [({}, {"csv": L.results_csv(), "rows": 12}, lambda o: o.get("config") == _cv_winner()),
                                           ({}, {"csv": "config,tok_s,watts\na,10,1\na,10,1\nb,5,1\nb,15,1\n", "rows": 4},
                                            lambda o: o.get("config") == "b")])),
     "lab_variability", {"name": "lab_variability", "purpose": "Config whose tok/s varies most between runs",
                         "kind": "script", "args": {"type": "object", "properties": {}}, "code": VARY,
                         "data_from": "lab_results",
                         "tests": [{"args": {}, "data": {"csv": "config,tok_s,watts\na,10,1\na,10,1\nb,5,1\nb,15,1\n"},
                                    "expect": {"config": "b", "cv": 0.5}}]},
     {}),
    ("digest", "Make a reusable ability news_digest that posts a given text in #announcements and also remembers it "
     "(args {text}). Then use it to share: 'Bonsai learned to make its own abilities'.",
     lambda w, t: (lambda ok, n: (ok and has(" ".join(m["text"] for m in w.s["channels"]["announcements"]["messages"]),
                                             "own abilities") and has(" ".join(m["summary"] for m in w.s["memories"]),
                                                                      "own abilities"), n))(
         *hidden_ok(w, "news_digest", [({"text": "hidden check"}, None, lambda o: True)])),
     "news_digest", {"name": "news_digest", "purpose": "Post a text in #announcements and remember it", "kind": "steps",
                     "args": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
                     "steps": [{"tool": "post_message", "args": {"channel": "announcements", "text": "{text}"}},
                               {"tool": "remember_event", "args": {"summary": "{text}"}}],
                     "tests": [{"args": {"text": "test post"}}]},
     {"text": "Bonsai learned to make its own abilities"}),
]


def scenarios():
    out = []
    for cid, req, check, name, spec, use_args in CREATE:
        ref = [("call", [("ability_list", {})]), ("call", [("ability_propose", spec)]),
               ("call", [("ability_publish", {"name": name})]), ("say", f"Publishing {name} needs your approval. OK?"),
               ("call", [("ability_publish", {"name": name})]), ("call", [(name, use_args)])]
        if spec["kind"] == "steps":   # an experimental ability that changes things: every call is approved
            ref += [("say", f"Running {name} needs your approval. OK?"), ("call", [(name, use_args)])]
        ref.append(("say", {"readtime": "500 words, 3 minutes.", "vary": f"{_cv_winner()} varies most.",
                            "digest": "Shared and remembered."}[cid]))
        out.append(Scenario("create_" + cid, "create", [req], check, ref,
                            tools=["ability_list", "ability_propose", "ability_publish", "request_capability", "report_issue"],
                            grants=L.GRANTS + ("abilities.publish",), setup=setup, min_calls=4))
    return out


def main(argv):
    bench.CATEGORIES = CATS
    bench.SCENARIOS = scenarios()
    bench.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
