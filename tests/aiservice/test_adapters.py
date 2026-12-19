"""The adapters against each consumer's CURRENT code, taken read-only from its branch with git archive.

For the same scripted server answers, the consumer's own client and the shared-client adapter must send the same
request bodies and return the same results. Skipped when the consumer branch isn't fetched (e.g. a shallow CI clone):
    git fetch origin claude/project-thread-qor2th claude/project-thread-wcwgau claude/project-thread-w9tu9t
Nothing on those branches is changed.
"""
import io
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest
from fake_server import FakeServer

from aiservice import ModelClient
from aiservice.adapters.bbw import OpenAIBackendShared
from aiservice.adapters.broadcast import commentary_line
from aiservice.adapters.workbench import WorkbenchClient
from aiservice.profiles import Profile

REPO = Path(__file__).resolve().parents[2]
BRANCHES = {"bbw": "claude/project-thread-qor2th", "workbench": "claude/project-thread-wcwgau",
            "broadcast": "claude/project-thread-w9tu9t"}


def extract(tmp_path, app, path):
    branch = BRANCHES[app]
    for ref in (f"origin/{branch}", branch):
        r = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", ref, path], capture_output=True)
        if r.returncode == 0:
            dest = tmp_path / app
            dest.mkdir()
            tarfile.open(fileobj=io.BytesIO(r.stdout)).extractall(dest, filter="data")
            return dest / path, subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", ref],
                                               capture_output=True, text=True).stdout.strip()
    pytest.skip(f"{branch} not fetched")


@pytest.fixture
def isolated_imports():
    before_path, before_mods = list(sys.path), set(sys.modules)
    yield
    sys.path[:] = before_path
    for m in set(sys.modules) - before_mods:
        del sys.modules[m]


def run_pair(script, original, shared):
    """Run the same scripted answers through both; -> (orig result, shim result, orig bodies, shim bodies)."""
    out = []
    for fn in (original, shared):
        s = FakeServer()
        s.steps = list(script)
        try:
            out.append((fn(s), s.bodies))
        finally:
            s.close()
    return out[0][0], out[1][0], out[0][1], out[1][1]


def outcome(call):
    try:
        return ("ok", call())
    except Exception as e:   # noqa: BLE001
        return ("error", type(e).__name__, getattr(e, "technical", None))


# ------------------------------------------------------------------ BBW
BBW_CASES = {
    "plain": [{"content": '{"finding": "ok"}'}],
    "cut_off_then_ok": [{"content": '{"a', "finish_reason": "length"}, {"content": '{"finding": "longer"}'}],
    "cut_off_twice": [{"content": "{", "finish_reason": "length"}, {"content": "{", "finish_reason": "length"}],
    "repair": [{"content": "I think the answer is fine."}, {"content": '{"finding": "fixed"}'}],
    "overloaded": [503],
    "bad_request": [400],
}

# deliberate differences (documented in aiservice/adapters/bbw.py): expected shim result from the original's
BBW_KNOWN = {
    "bad_request": lambda o: o[:2] + (False,),     # a 400 is not a technical failure (no fallback)
    "cut_off_then_ok": lambda o: o[:2] + ({**o[2], "input_tokens": 20, "output_tokens": 10},),   # both attempts counted
}


@pytest.mark.parametrize("case", sorted(BBW_CASES))
def test_bbw_backend_equivalent(case, tmp_path, monkeypatch, isolated_imports):
    src, rev = extract(tmp_path, "bbw", "bbw/bbw")
    sys.path.insert(0, str(src.parent))
    from bbw import llm  # the consumer's own module, from its branch
    monkeypatch.setenv("BBW_MAX_TOKENS", "4096")

    def original(s):
        be = llm.OpenAIBackend(base_url=s.url + "/v1", model="bonsai-9b")
        r = outcome(lambda: be.ask("reader", "SYS", "USER"))
        return r if r[0] == "error" else ("ok", r[1][0], {k: r[1][1].get(k) for k in ("input_tokens", "output_tokens",
                                                                                       "repaired", "backend")})

    def shared(s):
        be = OpenAIBackendShared(Profile("bbw", s.url + "/v1", "bonsai-9b", timeout_s=5),
                                 error_factory=lambda msg, technical: llm.BackendError(msg, technical=technical))
        r = outcome(lambda: be.ask("reader", "SYS", "USER"))
        return r if r[0] == "error" else ("ok", r[1][0], {k: r[1][1].get(k) for k in ("input_tokens", "output_tokens",
                                                                                       "repaired", "backend")})

    o, n, ob, nb = run_pair(BBW_CASES[case], original, shared)
    if case in BBW_KNOWN:   # a deliberate difference: check it is exactly that one
        o = BBW_KNOWN[case](o)
    assert n == o, f"bbw@{rev} {case}"
    assert nb == ob, f"bbw@{rev} {case}: request bodies differ"


# ------------------------------------------------------------------ Workbench
SCHEMA = {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
WB_TOOLS = [{"type": "function", "function": {"name": "search", "description": "Search", "parameters": {
    "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}}]
WB_CASES = {
    "schema": ([{"content": '{"x": "y"}'}], dict(schema=SCHEMA)),
    "schema_cut_off": ([{"content": '{"x": "', "finish_reason": "length"}], dict(schema=SCHEMA)),
    "tools_text": ([{"content": "<tool_call>\n<function=search>\n<parameter=query>\nq\n</parameter>\n</function>\n</tool_call>"}],
                   dict(schema=None, tools=WB_TOOLS)),
    "tools_server": ([{"content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                                      "function": {"name": "search", "arguments": '{"query": "q"}'}}]}],
                     dict(schema=None, tools=WB_TOOLS)),
    "busy": ([503], dict(schema=SCHEMA)),
}


@pytest.mark.parametrize("case", sorted(WB_CASES))
def test_workbench_client_equivalent(case, tmp_path, isolated_imports):
    src, rev = extract(tmp_path, "workbench", "experiments/workbench")
    sys.path.insert(0, str(src))
    import brain
    script, kw = WB_CASES[case]
    md = {"request_id": "req_test0001", "priority": "background", "conversation": "t1", "keep": False,
          "activity_id": "act_1", "class": "research", "rank": 1}
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]

    def call(client):
        r = outcome(lambda: client.chat(msgs, kw.get("schema"), 300, temperature=0.0, seed=1, metadata=dict(md),
                                        tools=kw.get("tools")))
        if r[0] == "error":
            return r[:2]
        text, u = r[1]
        return ("ok", text, {k: u[k] for k in ("prompt_tokens", "completion_tokens", "finish_reason", "tool_calls")})

    o, n, ob, nb = run_pair(script, lambda s: call(brain.Client(s.url, meta=True, timeout=5)),
                            lambda s: call(WorkbenchClient(s.url, meta=True, timeout=5)))
    if o[0] == "error":   # the Workbench catches any Exception; the shared client raises AIServiceError with a kind
        assert n == ("error", "AIServiceError") and o == ("error", "HTTPError"), f"workbench@{rev} {case}"
    else:
        assert n == o, f"workbench@{rev} {case}"
    assert nb == ob, f"workbench@{rev} {case}: request bodies differ"


def test_workbench_adapter_adds_parsed_tool_calls(fake):
    fake.steps = [{"content": "<tool_call>\n<function=search>\n<parameter=query>\nq\n</parameter>\n</function>\n</tool_call>"}]
    _, u = WorkbenchClient(fake.url, timeout=5).chat([{"role": "user", "content": "U"}], None, 100, tools=WB_TOOLS,
                                                     metadata={"request_id": "req_abcd1234"})
    assert u["tool_calls_parsed"][0].arguments == {"query": "q"} and u["call_id"].startswith("call_")


# ------------------------------------------------------------------ Broadcast
class Hub:
    def __init__(self):
        self.published = []

    def state(self):
        return {"feed": [{"seq": 1, "source": "chess", "text": "White plays e4 after 12 moves"}]}

    def try_publish(self, ev):
        self.published.append(ev)


def test_broadcast_commentary_equivalent(tmp_path, isolated_imports):
    src, rev = extract(tmp_path, "broadcast", "experiments/broadcast")
    sys.path.insert(0, str(src))
    from sources import commentary as C
    line = "White opens with e4 after 12 moves."

    def original(s):
        hub = Hub()
        C.CommentarySource(hub, s.url, model="bonsai-small").poll()
        return [e["text"] if isinstance(e, dict) else getattr(e, "text", e) for e in hub.published]

    def shared(s):
        prompt = "Events, oldest first:\n- (chess) White plays e4 after 12 moves"
        client = ModelClient(Profile("commentary", s.url + "/v1", "bonsai-small", timeout_s=5))
        return [C.clean(commentary_line(client, C.SYSTEM, prompt))]

    o, n, ob, nb = run_pair([{"content": line}], original, shared)
    assert len(o) == 1 and n == [line] and line in str(o[0]), f"broadcast@{rev}"
    assert nb == ob, f"broadcast@{rev}: request bodies differ"
