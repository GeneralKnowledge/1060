"""ModelClient + readiness against a scripted server."""
import pytest

from aiservice import AIServiceError, ModelClient, Tool, check_ready
from aiservice.profiles import Profile

SCHEMA = {"type": "object", "required": ["answer"], "properties": {"answer": {"type": "string"}}}


def prof(fake, server="serve", **kw):
    return Profile("t", fake.url + "/v1", "bonsai-9b", server=server, timeout_s=5, retry_backoff_s=0.01, **kw)


def test_plain_request_body_usage_and_record(fake):
    recs = []
    fake.steps = [{"content": "<think>pondering</think>\n\nHello", "echo_request_id": True}]
    c = ModelClient(prof(fake, top_k=20, seed=3, extra_body={"min_p": 0.05}), sink=recs.append)
    r = c.chat([{"role": "user", "content": "hi"}], max_tokens=50, activity={"priority": "background", "keep": False},
               tags={"role": "plan"})
    b = fake.bodies[0]
    assert b["max_tokens"] == 50 and b["top_k"] == 20 and b["seed"] == 3 and b["min_p"] == 0.05
    assert b["chat_template_kwargs"] == {"enable_thinking": False}
    assert b["request_id"].startswith("req_") and b["priority"] == "background" and b["keep"] is False
    assert r.text == "Hello" and r.reasoning == "pondering"
    rec = recs[0]
    assert rec is r.record and rec.outcome == "ok" and rec.total_tokens == 15 and rec.server_request_id == b["request_id"]
    assert rec.tags == {"role": "plan"} and rec.attempts == 1 and rec.latency_ms is not None


def test_activity_fields_only_for_serve_and_checked(fake):
    c = ModelClient(prof(fake, server="llama"))
    c.chat([{"role": "user", "content": "x"}], activity={"priority": "background"})
    assert "request_id" not in fake.bodies[0] and "priority" not in fake.bodies[0]
    with pytest.raises(AIServiceError) as e:
        ModelClient(prof(fake)).chat([{"role": "user", "content": "x"}], activity={"cancel": "req_1234"})
    assert e.value.kind == "invalid_request"


def test_structured_ok_and_failures(fake):
    recs = []
    c = ModelClient(prof(fake), sink=recs.append)
    fake.steps = [{"content": '```json\n{"answer": "42"}\n```'}]
    r = c.chat([{"role": "user", "content": "q"}], schema=SCHEMA)
    assert r.data == {"answer": "42"} and fake.bodies[-1]["response_format"]["type"] == "json_schema"
    for step, kind in (({"content": '{"answer": "4', "finish_reason": "length"}, "length"),
                       ({"content": "no json"}, "invalid_json"),
                       ({"content": '{"answer": 4}'}, "schema_mismatch")):
        fake.steps = [step]
        with pytest.raises(AIServiceError) as e:
            c.chat([{"role": "user", "content": "q"}], schema=SCHEMA)
        assert e.value.kind == kind and not e.value.technical and e.value.record.outcome == "error"
        assert e.value.record.prompt_tokens == 10       # usage of a failed call is still recorded
    assert [x.error_kind for x in recs] == [None, "length", "invalid_json", "schema_mismatch"]


def test_repair_once_never_for_cutoff(fake):
    c = ModelClient(prof(fake))
    fake.steps = [{"content": "oops"}, {"content": '{"answer": "fixed"}'}]
    r = c.chat([{"role": "user", "content": "q"}], schema=SCHEMA, repair=True)
    assert r.data == {"answer": "fixed"} and r.record.repaired and r.usage.prompt_tokens == 20
    assert fake.bodies[-1]["messages"][-1]["content"].startswith("That was not valid")
    fake.steps = [{"content": "{", "finish_reason": "length"}]
    n = len(fake.bodies)
    with pytest.raises(AIServiceError, match="cut off"):
        c.chat([{"role": "user", "content": "q"}], schema=SCHEMA, repair=True)
    assert len(fake.bodies) == n + 1
    fake.steps = [{"content": "x"}, {"content": "still x"}]
    with pytest.raises(AIServiceError) as e:
        c.chat([{"role": "user", "content": "q"}], schema=SCHEMA, repair=True)
    assert e.value.kind == "invalid_json" and e.value.record.repaired


def test_check_output_false_returns_raw(fake):
    fake.steps = [{"content": '{"answer": 4', "finish_reason": "length"}]
    r = ModelClient(prof(fake)).chat([{"role": "user", "content": "q"}], schema=SCHEMA, check_output=False)
    assert r.data is None and r.finish_reason == "length" and r.record.validation == "unchecked"


def test_unsupported_schema_keywords_refused_unless_partial(fake):
    """A constraint the client can't check (pattern) must never pass as fully validated."""
    recs = []
    c = ModelClient(prof(fake), sink=recs.append)
    pat = {"type": "object", "required": ["code"], "properties": {"code": {"type": "string", "pattern": "^[A-Z]{3}$"}}}
    with pytest.raises(AIServiceError) as e:
        c.chat([{"role": "user", "content": "q"}], schema=pat)
    assert e.value.kind == "invalid_request" and "pattern" in str(e.value) and fake.bodies == []
    assert recs[-1].outcome == "error" and recs[-1].attempts == 0
    fake.steps = [{"content": '{"code": "not three capitals"}'}]
    r = c.chat([{"role": "user", "content": "q"}], schema=pat, partial_schema=True)
    assert r.data == {"code": "not three capitals"}          # accepted, but marked as a partial check
    assert r.record.validation == "partial" and r.record.tags["unchecked_keywords"] == ["pattern"]
    nested = {"type": "object", "properties": {"xs": {"type": "array", "items": {"$ref": "#/$defs/x"}}},
              "$defs": {"x": {"type": "string"}}}
    with pytest.raises(AIServiceError, match=r"\$defs, \$ref"):
        c.chat([{"role": "user", "content": "q"}], schema=nested)
    fake.steps = [{"content": '{"answer": "a"}'}]
    assert c.chat([{"role": "user", "content": "q"}], schema=SCHEMA).record.validation == "full"


def test_tool_calls_serve_text_and_llama_parsed(fake):
    tools = [Tool("search", "s", {"type": "object", "required": ["query"], "properties": {"query": {"type": "string"}}})]
    fake.steps = [{"content": "<tool_call>\n<function=search>\n<parameter=query>\nkv cache\n</parameter>\n</function>\n</tool_call>"},
                  {"content": "", "tool_calls": [{"id": "call_1", "type": "function",
                                                  "function": {"name": "search", "arguments": '{"query": "kv"}'}}]},
                  {"content": "<tool_call>\n<function=rm>\n</function>\n</tool_call>"}]
    c = ModelClient(prof(fake))
    r1 = c.chat([{"role": "user", "content": "q"}], tools=tools)
    assert fake.bodies[-1]["tools"][0]["function"]["name"] == "search"
    assert r1.tool_calls[0].arguments == {"query": "kv cache"} and r1.record.tool_calls == 1
    r2 = c.chat([{"role": "user", "content": "q"}], tools=tools)
    assert r2.tool_calls[0].id == "call_1" and r2.tool_calls[0].source == "server"
    r3 = c.chat([{"role": "user", "content": "q"}], tools=tools)
    assert r3.record.tool_call_errors == 1 and not r3.tool_calls[0].valid
    fake.steps = [{"content": "<tool_call>\n<function=rm>\n</function>\n</tool_call>"}]
    with pytest.raises(AIServiceError) as e:
        c.chat([{"role": "user", "content": "q"}], tools=tools, strict_tools=True)
    assert e.value.kind == "invalid_tool_call"


def test_http_errors_mapped_and_retries_technical_only(fake):
    recs = []
    c = ModelClient(prof(fake, retries=1), sink=recs.append)
    fake.steps = [503, {"content": "ok"}]
    r = c.chat([{"role": "user", "content": "q"}])
    assert r.text == "ok" and r.record.attempts == 2
    for code, kind, tech in ((409, "cancelled", False), (400, "invalid_request", False), (500, "server_error", True)):
        fake.steps = [code, code]
        with pytest.raises(AIServiceError) as e:
            c.chat([{"role": "user", "content": "q"}])
        assert (e.value.kind, e.value.technical, e.value.status) == (kind, tech, code)
        assert e.value.record.attempts == (2 if tech else 1)
    assert recs[-1].error_kind == "server_error" and recs[-1].technical


def test_connection_refused_and_bad_response(fake):
    dead = Profile("dead", "http://127.0.0.1:9/v1", "m", timeout_s=2)
    with pytest.raises(AIServiceError) as e:
        ModelClient(dead).chat([{"role": "user", "content": "q"}])
    assert e.value.kind == "connection" and e.value.technical
    fake.steps = ["drop"]
    with pytest.raises(AIServiceError) as e:
        ModelClient(prof(fake)).chat([{"role": "user", "content": "q"}])
    assert e.value.kind == "connection"


def test_transcript_is_opt_in(fake, tmp_path):
    t = tmp_path / "t.jsonl"
    ModelClient(prof(fake), transcript_path=t).chat([{"role": "user", "content": "secret text"}])
    assert "secret text" in t.read_text()
    recs = []
    ModelClient(prof(fake), sink=recs.append).chat([{"role": "user", "content": "secret text"}])
    assert "secret text" not in str(recs[0].to_dict())


# ------------------------------------------------------------------ readiness
def test_ready_without_probe(fake):
    rep = check_ready(prof(fake))
    assert rep["ready"] and rep["status"] == "model_ok" and rep["models"]["match"] == "exact"
    assert rep["capabilities"]["cancel"]["status"] == "unverified" and fake.bodies == []


def test_ready_probe_reports_capabilities(fake):
    fake.steps = [{"content": "ok", "echo_request_id": True}, {"content": '{"ok": true}'}]
    rep = check_ready(prof(fake), probe=True)
    caps = rep["capabilities"]
    assert rep["status"] == "answers"
    assert caps["request_id_echo"]["status"] == "verified" and caps["json_schema"]["status"] == "verified"
    assert caps["cancel"]["status"] == "endpoint_only" and caps["streaming"]["status"] == "unverified"
    fake.steps = [{"content": "ok"}, {"content": "nope"}]
    fake.cancel = False
    caps = check_ready(prof(fake), probe=True)["capabilities"]
    # the server took the schema request but the answer didn't fit: the capability wasn't shown, not refused
    assert caps["request_id_echo"]["status"] == "unsupported" and caps["json_schema"]["status"] == "probe_failed"
    assert caps["cancel"]["status"] == "unsupported"                 # 404 on /v1/cancel
    fake.steps = [{"content": "ok"}, 400]                               # the server rejects response_format
    caps = check_ready(prof(fake), probe=True)["capabilities"]
    assert caps["json_schema"]["status"] == "unsupported"
    fake.steps = [{"content": "ok"}, {"content": '{"ok": tr', "finish_reason": "length"}]
    assert check_ready(prof(fake), probe=True)["capabilities"]["json_schema"]["status"] == "probe_failed"
    from aiservice.readiness import CAPABILITY_STATUSES
    assert {c["status"] for c in caps.values()} <= set(CAPABILITY_STATUSES)


def test_ready_states(fake):
    fake.models = ["Bonsai-9B-PQ2_0.gguf"]
    rep = check_ready(prof(fake))
    assert rep["ready"] and rep["models"]["match"] == "single_model_server" and rep["warnings"]
    fake.models = ["a", "b"]
    assert check_ready(prof(fake))["status"] == "up_no_model"
    fake.models, fake.health = ["bonsai-9b"], 503
    assert check_ready(prof(fake))["status"] == "loading"
    fake.health = None
    rep = check_ready(prof(fake))
    assert rep["ready"] and "no /health route" in rep["warnings"][0]
    dead = Profile("dead", "http://127.0.0.1:9/v1", "m")
    assert check_ready(dead, timeout=2)["status"] == "unreachable"
