"""Profiles, structured output and tool-call parsing (no server)."""
import json

import pytest

from aiservice import (
    AIServiceError,
    Tool,
    extract_json,
    get_profile,
    load_profiles,
    parse_tool_calls,
    validate,
)
from aiservice.profiles import Profile, parse_profiles
from aiservice.records import CallRecord, JsonlSink, read_records, summarise
from aiservice.structured import unsupported_keywords
from aiservice.tools import assistant_message, tool_result_message


# ------------------------------------------------------------------ profiles
def test_builtin_profiles_and_env_default(monkeypatch, tmp_path):
    monkeypatch.delenv("AI_PROFILES_FILE", raising=False)
    monkeypatch.setenv("AI_PROFILE", "local-llama")
    p = get_profile(path=None)
    assert p.name == "local-llama" and p.server == "llama"
    assert p.root_url == "http://127.0.0.1:8080"


def test_file_profiles_override_and_secrets_refused(tmp_path, monkeypatch):
    f = tmp_path / "p.toml"
    f.write_text('[profiles.laptop]\nserver = "serve"\nbase_url = "http://100.1.2.3:8080/v1/"\nmodel = "m"\nretries = 2\n'
                 '[profiles.local-serve]\nbase_url = "http://127.0.0.1:9000/v1"\nmodel = "x"\nserver = "serve"\n')
    ps = load_profiles(f)
    assert ps["laptop"].base_url == "http://100.1.2.3:8080/v1" and ps["laptop"].retries == 2
    assert ps["local-serve"].base_url.endswith(":9000/v1")
    with pytest.raises(AIServiceError, match="api_key_env"):
        parse_profiles({"profiles": {"x": {"base_url": "http://a", "model": "m", "api_key": "sk-123"}}})
    with pytest.raises(AIServiceError, match="unknown field"):
        parse_profiles({"profiles": {"x": {"base_url": "http://a", "model": "m", "colour": "red"}}})
    with pytest.raises(AIServiceError, match="not available yet"):
        Profile("c", "https://api.anthropic.com", "claude", kind="anthropic")
    with pytest.raises(AIServiceError, match="does not exist"):
        load_profiles(tmp_path / "missing.toml")
    assert get_profile("laptop", f, model="other").model == "other"


def test_api_key_from_named_variable_only(monkeypatch):
    p = Profile("r", "https://example.invalid/v1", "m", api_key_env="TEST_AI_KEY")
    monkeypatch.delenv("TEST_AI_KEY", raising=False)
    with pytest.raises(AIServiceError) as e:
        p.api_key()
    assert e.value.kind == "config"
    monkeypatch.setenv("TEST_AI_KEY", "sk-secret-value")
    assert p.api_key() == "sk-secret-value" and "sk-secret" not in json.dumps(p.public())


# ------------------------------------------------------------------ structured
@pytest.mark.parametrize("text", ['{"a": 1}', '```json\n{"a": 1}\n```', '<think>hmm {"b":2}</think>\n{"a": 1}',
                                  'reasoning...</think>{"a": 1} trailing', 'Sure: {"a": 1}'])
def test_extract_json_forms(text):
    assert extract_json(text) == {"a": 1}


def test_extract_json_errors():
    with pytest.raises(ValueError, match="no JSON"):
        extract_json("nothing here")
    with pytest.raises(ValueError, match="invalid JSON"):
        extract_json('{"a": ')


SCHEMA = {"type": "object", "required": ["kind", "n", "tags"], "additionalProperties": False,
          "properties": {"kind": {"enum": ["a", "b"]}, "n": {"type": "integer", "minimum": 0, "maximum": 9},
                         "tags": {"type": "array", "items": {"type": "string", "maxLength": 3}, "maxItems": 2},
                         "opt": {"type": ["string", "null"]}}}


def test_validate_subset():
    assert validate({"kind": "a", "n": 3, "tags": ["x"]}, SCHEMA) == []
    errs = validate({"kind": "c", "n": 3.5, "tags": ["long", "b", "c"], "extra": 1}, SCHEMA)
    joined = " | ".join(errs)
    for want in ("$.kind", "$.n: expected integer", "$.tags: more than 2", "$.tags[0]: longer than 3", "unexpected 'extra'"):
        assert want in joined, (want, errs)
    assert validate({"kind": "a", "n": True, "tags": []}, SCHEMA) == ["$.n: expected integer, got bool"]
    assert "missing 'tags'" in validate({"kind": "a", "n": 1}, SCHEMA)[0]
    assert validate({"x": 1}, {"anyOf": [{"required": ["x"]}, {"required": ["y"]}]}) == []
    assert unsupported_keywords({"type": "string", "pattern": "^a"}) == {"pattern"}


# ------------------------------------------------------------------ tools
TOOLS = [Tool("search", "Search the corpus", {"type": "object", "required": ["query"], "properties": {
             "query": {"type": "string"}, "k": {"type": "integer", "minimum": 1}}}),
         Tool("calc", "Evaluate", {"type": "object", "required": ["expr"], "properties": {"expr": {"type": "string"}}})]

XML = ("Let me look.\n<tool_call>\n<function=search>\n<parameter=query>\n27B tok/s\n</parameter>\n"
       "<parameter=k>\n5\n</parameter>\n</function>\n</tool_call>")


def test_qwen_xml_calls_converted_by_schema():
    calls, text = parse_tool_calls(XML, None, TOOLS)
    assert text == "Let me look."
    assert [(c.name, c.arguments, c.source, c.valid) for c in calls] == [("search", {"query": "27B tok/s", "k": 5}, "xml", True)]
    # a string parameter that looks like a number stays a string
    calls, _ = parse_tool_calls("<tool_call>\n<function=calc>\n<parameter=expr>\n42\n</parameter>\n</function>\n</tool_call>",
                                None, TOOLS)
    assert calls[0].arguments == {"expr": "42"}


def test_json_form_and_server_form():
    calls, _ = parse_tool_calls('<tool_call>{"name": "calc", "arguments": {"expr": "2+2"}}</tool_call>', None, TOOLS)
    assert calls[0].arguments == {"expr": "2+2"} and calls[0].source == "json" and calls[0].valid
    server = [{"id": "call_x1", "type": "function", "function": {"name": "search", "arguments": '{"query": "q"}'}}]
    calls, text = parse_tool_calls("", server, TOOLS)
    assert calls[0].id == "call_x1" and calls[0].arguments == {"query": "q"} and calls[0].source == "server"


def test_tool_call_errors_reported_not_raised():
    calls, _ = parse_tool_calls("<tool_call>\n<function=delete_all>\n</function>\n</tool_call>", None, TOOLS)
    assert "unknown tool" in calls[0].errors[0]
    calls, _ = parse_tool_calls("<tool_call>\n<function=search>\n<parameter=k>\n0\n</parameter>\n</function>\n</tool_call>",
                                None, TOOLS)
    assert any("missing 'query'" in e for e in calls[0].errors) and any("minimum" in e for e in calls[0].errors)
    calls, _ = parse_tool_calls("<tool_call>not json</tool_call>", None, TOOLS)
    assert calls[0].errors == ["could not read the <tool_call> block"]
    bad = [{"id": "c", "function": {"name": "calc", "arguments": "{broken"}}]
    assert parse_tool_calls("", bad, TOOLS)[0][0].errors == ["arguments are not valid JSON"]


def test_messages_round_trip():
    calls, text = parse_tool_calls(XML, None, TOOLS)
    m = assistant_message(text, calls)
    assert json.loads(m["tool_calls"][0]["function"]["arguments"]) == {"query": "27B tok/s", "k": 5}
    t = tool_result_message(calls[0], {"hits": 2})
    assert t["role"] == "tool" and t["tool_call_id"] == calls[0].id and json.loads(t["content"]) == {"hits": 2}
    with pytest.raises(ValueError):
        Tool("bad name", "x")


# ------------------------------------------------------------------ records
def test_records_sink_and_summary(tmp_path):
    sink = JsonlSink(tmp_path / "sub" / "calls.jsonl")
    for i, outcome in enumerate(["ok", "ok", "error"]):
        r = CallRecord(f"call_{i}", f"req_{i:04d}", "p", "openai", "serve", "m", 0.0, "h", outcome=outcome,
                       prompt_tokens=10, completion_tokens=2, latency_ms=100,
                       error_kind=None if outcome == "ok" else "timeout")
        sink(r)
    rows = read_records(tmp_path / "sub" / "calls.jsonl")
    assert len(rows) == 3 and rows[0]["schema"] == "aiservice.call/1"
    s = summarise(rows)["p"]
    assert s["calls"] == 3 and s["ok"] == 2 and s["errors"] == {"timeout": 1} and s["prompt_tokens"] == 30


def _writer(path, wid, n, big):
    sink = JsonlSink(path)
    for i in range(n):
        size = 1_200_000 if (big and i % 10 == 0) else 200      # some records far beyond PIPE_BUF and page size
        sink(CallRecord(f"call_{wid}_{i}", f"req_{wid:04d}{i:04d}", "p", "openai", "serve", "m", 0.0, "x" * size,
                        tags={"w": wid, "i": i}))


def test_sink_whole_lines_across_processes(tmp_path):
    import multiprocessing as mp
    path = tmp_path / "calls.jsonl"
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_writer, args=(str(path), w, 60, w % 2 == 0)) for w in range(8)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(120)
        assert p.exitcode == 0
    rows = read_records(path)                       # every line parses: no torn or interleaved lines
    assert len(rows) == 8 * 60
    assert {(r["tags"]["w"], r["tags"]["i"]) for r in rows} == {(w, i) for w in range(8) for i in range(60)}
    assert sum(len(r["prompt_sha256"]) > 1_000_000 for r in rows) == 4 * 6
