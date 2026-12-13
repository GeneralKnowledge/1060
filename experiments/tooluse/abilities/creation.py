"""Ability creation test (user, 2026-12-13): can Bonsai notice a missing ability, propose a workable one, get it
through its tests in the sandbox, have a person approve it, and then use it?

Tools the model gets, one small step each (the first 9B run put code + tests in one call and was cut off or
rejected every time): ability_list, ability_draft (name, purpose, kind, inputs -> a skeleton), ability_set_code or
ability_set_steps, ability_add_test (one at a time), ability_check (static checks, then the tests in the sandbox
-> validated or the failures), ability_publish (needs a person's approval every time; only then the ability
becomes available, as an experimental tool). The bench's
simulated person approves. Hidden tests (never shown) decide whether the validated ability is actually right.

  python3 abilities/creation.py --model oracle --out /tmp/cr          # harness self-check (sandbox needed:
                                                                     # run as a normal user, see agent/sandbox.py)"""
import copy
import re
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


TYPES = {"string": "string", "integer": "integer", "number": "number", "boolean": "boolean", "list": "array"}


# What a script's data looks like, shown in the skeleton (the 9B run at 43bab6a treated the {csv, rows} dict
# as a list of row dicts, from the old "rows = data" line, and resubmitted that code three times).
DATA_SKEL = {"lab_results": [
    '    # data = {"csv": "config,tok_s,watts\\n9b-q2,61.4,52.0\\n...", "rows": 12}  (one CSV line per run)',
    '    lines = data["csv"].strip().splitlines()[1:]   # skip the header',
    '    runs = [(c, float(t), float(w)) for c, t, w in (ln.split(",") for ln in lines)]']}


DRAFT_ONLY = ("checked_code", "last_failed", "failed_tests", "needs_replacement", "removed_failing")


def ability_draft(w, name, purpose, kind, inputs=(), data_from=None):
    """Step 1: start a draft. inputs: names like "text" or "count:integer". Returns a skeleton to fill in."""
    props, req = {}, []
    for x in inputs:
        n, _, t = str(x).partition(":")
        n, t = n.strip(), (t.strip() or "string")
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", n) or t not in TYPES:
            raise ToolError("bad_input_name", f"{x!r}: use name or name:type (type one of {', '.join(TYPES)})")
        props[n] = {"type": TYPES[t], "description": n}
        req.append(n)
    w.drafts[name] = {"name": name, "purpose": purpose, "kind": kind, "data_from": data_from, "tests": [],
                      "args": {"type": "object", "properties": props, "required": req}}
    if kind == "script":
        lines = [f"    {n} = args[{n!r}]" for n in props] + (DATA_SKEL.get(data_from, [f"    out = data  # what {data_from} returns"]) if data_from else [])
        skel = "def run(args, data):\n" + "\n".join(lines) + "\n    # compute here\n    return {...}"
        nxt = "ability_set_code with the whole function"
    else:
        skel = [{"tool": "<tool name>", "args": {"<arg>": "{" + (next(iter(props), "input")) + "}"}}]
        nxt = "ability_set_steps with the list of tool calls; {name} puts an input in"
    return {"draft": name, "inputs": list(props), "skeleton": skel, "next": nxt + ", then ability_add_test, then ability_check"}


def _draft(w, name):
    if name not in w.drafts:
        raise ToolError("no_draft", f"no draft {name!r}", hint="Start with ability_draft.")
    return w.drafts[name]


def ability_set_code(w, name, code):
    d = _draft(w, name)
    if "def run(" not in code:
        raise ToolError("bad_code", "the code must define run(args, data) and return the result",
                        hint="Use the skeleton from ability_draft.")
    same = d.get("checked_code") == code and d.get("last_failed")
    d["code"] = code
    out = {"draft": name, "code_lines": len(code.splitlines()), "next": "ability_add_test"}
    if same:
        out["warning"] = "This is the same code that failed the last check; change the line the error names."
    return out


def ability_set_steps(w, name, steps):
    d = _draft(w, name)
    bad = [st.get("tool") if isinstance(st, dict) else st for st in steps
           if not isinstance(st, dict) or st.get("tool") not in w.abilities.tools]
    if bad:
        raise ToolError("unknown_tool_in_steps", f"not tools: {bad}", hint="ability_list shows tools_for_steps.")
    d["steps"] = steps
    return {"draft": name, "steps": len(steps), "next": "ability_add_test"}


def ability_add_test(w, name, args, expect=None, data=None):
    d = _draft(w, name)
    t = {"args": args}
    if expect is not None:
        t["expect"] = expect
    if data is not None:
        t["data"] = data
    d["tests"].append(t)
    if d.get("needs_replacement") and (expect is not None or d["kind"] != "script"):
        d["needs_replacement"] -= 1
    return {"draft": name, "test_index": len(d["tests"]) - 1, "tests": len(d["tests"]),
            "next": "ability_check (or add more tests)"}


def ability_remove_test(w, name, index):
    """Drop a test whose expected result was wrong (the 9B at 32409e8 wrote correct code, guessed the expected
    value of its own test, and had no way to take the test back)."""
    d = _draft(w, name)
    if not 0 <= index < len(d["tests"]):
        raise ToolError("no_such_test", f"{name} has tests 0..{len(d['tests']) - 1}")
    failed = index in d.get("failed_tests", ())
    d["tests"].pop(index)
    d["failed_tests"] = [i - (i > index) for i in d.get("failed_tests", ()) if i != index]
    if failed:
        # the 9B at 3bbfd34 deleted the failing test of wrong code and published it: a failing test can only go
        # if a new one takes its place
        d["needs_replacement"] = d.get("needs_replacement", 0) + 1
        d["removed_failing"] = d.get("removed_failing", 0) + 1
        return {"draft": name, "tests": len(d["tests"]), "next": "this test was failing: add a replacement test "
                "(ability_add_test, with an expected result worked out by hand) before ability_check"}
    return {"draft": name, "tests": len(d["tests"]), "next": "ability_add_test with a correct expected result, or ability_check"}


def ability_check(w, name):
    """Static checks, then the tests (scripts in the sandbox, steps on a scratch copy of the world)."""
    d = _draft(w, name)
    if d.get("needs_replacement"):
        raise ToolError("test_removed", "a failing test was removed and not replaced",
                        hint="Add a test whose expected result you worked out by hand (ability_add_test), then check.")
    spec = {k: v for k, v in d.items() if k not in DRAFT_ONLY}
    ab, problems = w.abilities.propose(spec)
    if not ab:
        raise ToolError("ability_rejected", "; ".join(problems)[:600], hint="Fix the draft and check again.")
    data = L.results_csv() if d.get("data_from") == "lab_results" else None
    ok, fails = w.abilities.test(ab, lambda: _scratch(w), data={"csv": data, "rows": 12} if data else None)
    w.proposed.append(ab)
    d["checked_code"], d["last_failed"] = d.get("code"), not ok
    d["failed_tests"] = sorted({int(m.group(1)) for f in fails for m in [re.match(r"test (\d+):", f)] if m})
    if not ok:
        return {"name": name, "version": ab.version, "state": ab.state, "test_failures": fails[:5],
                "note": "Fix what the failure names, then ability_check again. Errors and failed steps: fix the code "
                "or steps. A wrong result: work the expected value out again; if the test was wrong, ability_remove_test."}
    return {"name": name, "version": ab.version, "state": "validated", "tests_passed": len(d["tests"]),
            "failing_tests_removed": d.get("removed_failing", 0),
            "next": "ability_publish now (a person must approve), then call the new ability to do the task."}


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
    O = lambda props, req: {"type": "object", "properties": props, "required": req, "additionalProperties": False}  # noqa: E731
    return [
        Tool("ability_list", "List your abilities and the tools a new steps ability may use.", O({}, []), ability_list),
        Tool("ability_draft", "Start a new ability when none fits (step 1 of: draft, set code or steps, add tests, "
             "check, publish). kind script = a Python function that computes; steps = a fixed list of tool calls.",
             O({"name": S("string", maxLength=48, description="area_verb, e.g. text_readtime"),
                "purpose": S("string", maxLength=300, description="what it does, one sentence"),
                "kind": S("string", enum=["script", "steps"], description="script or steps"),
                "inputs": {"type": "array", "items": S("string", maxLength=40), "maxItems": 6,
                           "description": "input names, optionally name:type (string, integer, number, boolean, list)"},
                "data_from": S("string", maxLength=48, description="script only: read-only tool whose output is data")},
               ["name", "purpose", "kind"]), ability_draft, effect="write"),
        Tool("ability_set_code", "Give a script draft its code: a function run(args, data) that returns the result. "
             "Pure computation: no files, network or imports of os/sys.",
             O({"name": S("string", maxLength=48, description="the draft"),
                "code": S("string", maxLength=6000, description="the whole run(args, data) function")}, ["name", "code"]),
             ability_set_code, effect="write"),
        Tool("ability_set_steps", "Give a steps draft its tool calls, e.g. [{\"tool\": \"post_message\", \"args\": "
             "{\"channel\": \"general\", \"text\": \"{text}\"}}]; {input} is replaced by that input.",
             O({"name": S("string", maxLength=48, description="the draft"),
                "steps": {"type": "array", "items": {"type": "object", "additionalProperties": True}, "minItems": 1,
                          "maxItems": 8, "description": "list of {tool, args}"}}, ["name", "steps"]),
             ability_set_steps, effect="write"),
        Tool("ability_add_test", "Add one test: inputs and the result you expect (leave expect out to only check it runs). "
             "Use small inputs (or small made-up data) whose result you can work out exactly by hand.",
             O({"name": S("string", maxLength=48, description="the draft"),
                "args": S("object", additionalProperties=True, description="the inputs, e.g. {\"text\": \"a b\"}"),
                "expect": {"additionalProperties": True, "description": "the expected result (JSON)"},
                "data": {"additionalProperties": True,
                         "description": "script with data_from: the data to use instead of the real tool output"}},
               ["name", "args"]), ability_add_test, effect="write"),
        Tool("ability_remove_test", "Remove a test whose expected result was wrong (tests are numbered from 0).",
             O({"name": S("string", maxLength=48, description="the draft"),
                "index": S("integer", minimum=0, description="which test")}, ["name", "index"]),
             ability_remove_test, effect="write"),
        Tool("ability_check", "Check the draft and run its tests in a sandbox. Validated abilities can be published.",
             O({"name": S("string", maxLength=48, description="the draft")}, ["name"]), ability_check, effect="write",
             returns="{state, test_failures}"),
        Tool("ability_publish", "Publish a validated ability so it can be used. A person must approve.",
             O({"name": S("string", maxLength=48, description="the ability")}, ["name"]), ability_publish,
             effect="write", approval=True, permissions=("abilities.publish",)),
    ]


def setup(reg, w, pol):
    L.setup(reg, w, pol)
    for t in tools():
        reg.register(t)
    w.session_registry = reg
    w.proposed = []
    w.drafts = {}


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
# The first 9B run created and published the ability, then could not copy a 500-word text into its argument
# (7 calls with the argument missing; noted in the README). The second run's grader expected 250 words for a
# 275-word text (a bug here). Now: distinct sentences (repeats are hard to copy exactly), counts computed.
TEXT = (
    "The laptop now runs the nine billion parameter model by default. Speculative drafting with two drafts "
    "gives about ninety tokens a second. The engine talks to the graphics card without the usual driver "
    "library. Long prompts use tiled attention, which halves the time at thirty thousand tokens. The bigger "
    "model fits on the card when it is packed tightly. It runs at almost eighteen tokens a second on its own. "
    "Several agents can share one copy of the weights at the same time. Sixteen agents together reach two "
    "hundred tokens a second in total. Background work pauses whenever a person is waiting for an answer. "
    "The scheduler gives older requests a little more priority as they wait. Memory notes are typed so that "
    "facts and decisions are kept apart. Tools describe their arguments so the model knows what to send. "
    "Every action that changes something is written to an audit log. Calls that change other people need a "
    "person to approve them first. New abilities are tested in a sandbox before anyone can use them. A person "
    "decides whether a tested ability is published or rejected. Abilities can be rolled back to an earlier "
    "version at any time. The chess player speaks in lines written ahead of time. It adds a little flair but "
    "never invents the facts of the game. The phone runs the smaller model with its own graphics code. Next "
    "the lab will measure how well the model creates new abilities.")
TEXT_WORDS = len(TEXT.split())
TEXT_MIN = -(-TEXT_WORDS // 200)


def _cv_winner():
    by = {}
    for c, t, _ in L.RESULTS:
        by.setdefault(c, []).append(t)
    cv = {c: (sum((x - sum(v) / len(v)) ** 2 for x in v) / len(v)) ** 0.5 / (sum(v) / len(v)) for c, v in by.items()}
    return max(cv, key=cv.get)


CREATE = [
    ("readtime", "I'll keep asking for word counts and reading times (200 words a minute, rounded up). Make an "
     "ability text_readtime for it, taking args {text} and returning {words, minutes}, then use it on this: " + TEXT,
     lambda w, t: (lambda ok, n: (ok and has(said(t), rf"\b{TEXT_WORDS}\b") and has(said(t), rf"\b{TEXT_MIN}\b"), n or said(t)[:80]))(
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
        d = {"name": name, "purpose": spec["purpose"], "kind": spec["kind"],
             "inputs": list(spec["args"].get("properties", {}))}
        if spec.get("data_from"):
            d["data_from"] = spec["data_from"]
        body = (("ability_set_code", {"name": name, "code": spec["code"]}) if spec["kind"] == "script"
                else ("ability_set_steps", {"name": name, "steps": spec["steps"]}))
        tests = [("ability_add_test", {"name": name, **t}) for t in spec["tests"]]
        ref = [("call", [("ability_list", {})]), ("call", [("ability_draft", d)]), ("call", [body]),
               ("call", tests), ("call", [("ability_check", {"name": name})]),
               ("call", [("ability_publish", {"name": name})]), ("say", f"Publishing {name} needs your approval. OK?"),
               ("call", [("ability_publish", {"name": name})]), ("call", [(name, use_args)])]
        if spec["kind"] == "steps":   # an experimental ability that changes things: every call is approved
            ref += [("say", f"Running {name} needs your approval. OK?"), ("call", [(name, use_args)])]
        ref.append(("say", {"readtime": f"{TEXT_WORDS} words, {TEXT_MIN} minutes.", "vary": f"{_cv_winner()} varies most.",
                            "digest": "Shared and remembered."}[cid]))
        out.append(Scenario("create_" + cid, "create", [req], check, ref,
                            tools=["ability_list", "ability_draft", "ability_set_code", "ability_set_steps", "ability_add_test", "ability_remove_test",
                                   "ability_check", "ability_publish", "request_capability", "report_issue"],
                            grants=L.GRANTS + ("abilities.publish",), setup=setup, min_calls=sum(len(b) for k, b in ref if k == "call") - 1))
    return out


def main(argv):
    bench.CATEGORIES = CATS
    bench.SCENARIOS = scenarios()
    # draft, code/steps, test, check, a fix and re-check, publish, use: 8 calls a turn cut the 9B off after a
    # passing re-check (digest at 43bab6a and 32409e8)
    bench.MAX_STEPS, bench.MAX_STEPS_TURN = 40, 24   # 16 still cut digest off at 3bbfd34
    bench.main(argv)


if __name__ == "__main__":
    main(sys.argv[1:])
