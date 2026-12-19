"""The client against the REAL serve.py (read-only from the Workbench branch, which carries the newest serve.py),
on CPU: serve.py's own selftest kit stands in for the GPU engine (a synthetic tokenizer GGUF + a protocol emulator of
bonsai_serve that "wants" to write a fixed answer). This proves the HTTP contract the client relies on, not model
quality. --builtin-template: the tiny GGUF's own template has no tools block; the built-in one is serve.py's Qwen3.5
form (serve.py's template_tools.py checks the real template separately). Two server modes: single (the default) and --agents 2 --agent-policy (the scheduling contract).
Skipped when the branch isn't fetched:  git fetch origin claude/project-thread-wcwgau
"""
import io
import os
import socket
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from aiservice import AIServiceError, ModelClient, Tool, check_ready
from aiservice.profiles import Profile

REPO = Path(__file__).resolve().parents[2]
REF = "claude/project-thread-wcwgau"
BONSAI = "experiments/llmasm/bonsai"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module", params=["single", "policy"])
def serve(request, tmp_path_factory):
    tar = None
    for ref in (f"origin/{REF}", REF):
        r = subprocess.run(["git", "-C", str(REPO), "archive", "--format=tar", ref, BONSAI], capture_output=True)
        if r.returncode == 0:
            tar = r.stdout
            rev = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", ref], capture_output=True,
                                 text=True).stdout.strip()
            break
    if tar is None:
        pytest.skip(f"{REF} not fetched")
    t = tmp_path_factory.mktemp("serve")
    tarfile.open(fileobj=io.BytesIO(tar)).extractall(t, filter="data")
    d = t / BONSAI
    subprocess.run([sys.executable, str(d / "serve_selftest/make_gguf.py"), str(t / "tiny.gguf")], check=True,
                   capture_output=True)
    fake = t / "fake_serve"
    fake.write_text(f'#!/bin/bash\nexec {sys.executable} "{d}/serve_selftest/fake_engine.py" "$@"\n')
    fake.chmod(0o755)
    port = _free_port()
    extra = ["--agents", "2", "--agent-policy"] if request.param == "policy" else []
    log = open(t / "server.log", "w")
    p = subprocess.Popen([sys.executable, str(d / "serve.py"), "--model", str(t / "tiny.gguf"), "--ctx", "4096",
                          "--port", str(port), "--builtin-template", *extra], env={**os.environ, "BONSAI_SERVE_EXE": str(fake)},
                         stdout=log, stderr=subprocess.STDOUT)
    prof = Profile(f"serve-{request.param}", f"http://127.0.0.1:{port}/v1", "tiny.gguf", server="serve", timeout_s=60)
    for _ in range(80):
        if check_ready(prof, timeout=1)["ready"]:
            break
        time.sleep(0.25)
    else:
        p.kill()
        pytest.fail("serve.py did not start: " + (t / "server.log").read_text()[-800:])
    yield request.param, prof, rev
    p.terminate()
    p.wait(10)


def test_readiness_and_capabilities(serve):
    mode, prof, rev = serve
    rep = check_ready(prof, probe=True)
    assert rep["status"] == "answers", rep
    assert rep["models"]["match"] == "exact"
    caps = rep["capabilities"]
    assert caps["json_schema"]["status"] == "verified", caps
    # request_id is echoed only with --agent-policy; cancel answers "unknown" for a random id in both modes
    assert caps["request_id_echo"]["status"] == ("verified" if mode == "policy" else "absent"), caps
    assert caps["cancel"]["status"] == "endpoint_only"


def test_plain_and_schema_requests(serve):
    mode, prof, rev = serve
    recs = []
    c = ModelClient(prof, sink=recs.append)
    r = c.chat([{"role": "user", "content": "hi"}], max_tokens=64, activity={"priority": "background", "keep": False})
    assert r.text == "Hello, world! This is the test." and r.finish_reason == "stop"
    assert r.usage.prompt_tokens > 0 and r.usage.completion_tokens > 0
    schema = {"type": "object", "properties": {"thought": {"type": "string", "maxLength": 400},
                                               "action": {"enum": ["write", "read", "done"]}},
              "required": ["thought", "action"]}
    r = c.chat([{"role": "user", "content": "answer in json"}], schema=schema, max_tokens=300)
    assert r.data["action"] in ("write", "read", "done")
    with pytest.raises(AIServiceError) as e:
        c.chat([{"role": "user", "content": "answer in json"}], schema=schema, max_tokens=3)
    assert e.value.kind == "length"
    with pytest.raises(AIServiceError) as e:   # serve.py refuses a malformed activity field with 400
        c.chat([{"role": "user", "content": "hi"}], activity={"rank": 99})
    assert e.value.kind == "invalid_request" and e.value.status == 400
    assert [x.outcome for x in recs] == ["ok", "ok", "error", "error"]
    assert all(x.server_request_id == (x.request_id if mode == "policy" else None) for x in recs[:2])


def test_tools_reach_the_template(serve):
    """serve.py renders the tools into the prompt (it does not parse calls; the client does, from the text)."""
    mode, prof, rev = serve
    c = ModelClient(prof)
    tools = [Tool("search_corpus", "Search the project corpus", {"type": "object", "properties": {
        "query": {"type": "string"}}, "required": ["query"]})]
    body = c.build_body([{"role": "user", "content": "hi"}], tools=tools, request_id="req_abcd1234")
    prompt = c.request_json("POST", prof.root_url + "/apply-template", body)["prompt"]
    assert "search_corpus" in prompt and "<tools>" in prompt
    r = c.chat([{"role": "user", "content": "hi"}], tools=tools, max_tokens=64)
    assert r.tool_calls == [] and r.text == "Hello, world! This is the test."
