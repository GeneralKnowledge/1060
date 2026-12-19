"""The optional Claude backend, with a fake SDK (no network, no key needed)."""
import sys, types

import pytest


class FakeErr(Exception):
    pass


def fake_sdk(replies):
    m = types.ModuleType("anthropic")
    for n in ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "BadRequestError",
              "APIConnectionError", "APITimeoutError", "RateLimitError", "InternalServerError", "APIStatusError"):
        setattr(m, n, type(n, (FakeErr,), {}))
    seen = []

    class Stream:
        def __init__(self, kw): self.kw = kw
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_final_message(self):
            seen.append(self.kw)
            r = replies.pop(0)
            if isinstance(r, Exception):
                raise r
            text, stop = r
            return types.SimpleNamespace(
                model=self.kw["model"], stop_reason=stop,
                content=[types.SimpleNamespace(type="thinking"), types.SimpleNamespace(type="text", text=text)],
                usage=types.SimpleNamespace(input_tokens=1000, output_tokens=500, cache_read_input_tokens=0,
                                            cache_creation_input_tokens=0))

    class Messages:
        def stream(self, **kw): return Stream(kw)

    class Client:
        def __init__(self, **kw):
            self.init = kw
            self.messages = Messages()
            self.beta = types.SimpleNamespace(messages=Messages())
    m.Anthropic = Client
    m.seen = seen
    return m


@pytest.fixture
def claude(monkeypatch, env):
    def make(replies):
        sdk = fake_sdk(replies)
        monkeypatch.setitem(sys.modules, "anthropic", sdk)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
        return sdk
    return make


def test_needs_key_from_environment(env, monkeypatch):
    from bbw import llm
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(llm.BackendError) as e:
        llm.AnthropicBackend()
    assert e.value.permanent


def test_json_answer_usage_and_cost(claude):
    sdk = claude([('{"claims": []}', "end_turn")])
    from bbw import llm
    out, meta = llm.AnthropicBackend().ask("reader", "SYSTEM", "USER")
    assert out == {"claims": []}
    assert meta["model"] == "claude-opus-5-5" and meta["input_tokens"] == 1000 and meta["output_tokens"] == 500
    assert meta["cost_usd"] == pytest.approx((1000 * 4 + 500 * 20) / 1e6)
    kw = sdk.seen[0]
    assert kw["system"] == "SYSTEM" and kw["messages"][0]["content"] == "USER"   # identical prompts
    assert kw["thinking"] == {"type": "adaptive"} and kw["output_config"] == {"effort": "medium"}


def test_one_json_repair_then_fail(claude):
    claude([("not json", "end_turn"), ("still not json", "end_turn")])
    from bbw import llm
    with pytest.raises(Exception):
        llm.AnthropicBackend().ask("reader", "S", "U")


def test_refusal_is_permanent_and_never_switches(claude, monkeypatch):
    claude([("", "refusal")])
    monkeypatch.setenv("BBW_BACKEND", "anthropic")
    monkeypatch.setenv("BBW_FALLBACK", "file")
    from bbw import llm
    with pytest.raises(llm.BackendError) as e:
        llm.get_backend().ask("reader", "S", "U")
    assert e.value.permanent and not e.value.technical


def test_technical_failure_uses_named_fallback_and_records_it(claude, monkeypatch):
    sdk = claude([])
    sdk.seen  # noqa
    from bbw import llm
    monkeypatch.setenv("BBW_BACKEND", "anthropic")
    monkeypatch.setenv("BBW_FALLBACK", "file")
    be = llm.get_backend()
    be.primary._call = lambda *a: (_ for _ in ()).throw(llm.BackendError("down", technical=True))
    with pytest.raises(llm.Pending):          # the file mailbox took the call
        be.ask("reader", "S", "U")


def test_no_fallback_unless_named(claude, monkeypatch):
    claude([])
    from bbw import llm
    monkeypatch.setenv("BBW_BACKEND", "anthropic")
    monkeypatch.delenv("BBW_FALLBACK", raising=False)
    assert isinstance(llm.get_backend(), llm.AnthropicBackend)


def test_story_cost_cap(env, monkeypatch):
    from bbw import agents, llm
    monkeypatch.setenv("BBW_MAX_COST_USD_PER_STORY", "0.50")
    with pytest.raises(llm.BackendError) as e:
        agents._ask({"story_id": "x", "calls": [{"cost_usd": 0.6}]}, "auditor", "S", "U")
    assert e.value.permanent


def test_openai_cut_off_answer_retries_with_more_room(monkeypatch):
    from bbw import llm
    b = llm.OpenAIBackend(base_url="http://x/v1", max_tokens=2048)
    sent = []

    def post(body):
        sent.append(body["max_tokens"])
        if body["max_tokens"] < 4096:
            return {"choices": [{"finish_reason": "length", "message": {"content": '{"a": [1,'}}]}
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"a": [1, 2]}'}}]}
    monkeypatch.setattr(b, "_post", post)
    out, _ = b.ask("reader", "s", "u")
    assert out == {"a": [1, 2]} and sent == [2048, 4096]


def test_openai_cut_off_twice_fails_clearly(monkeypatch):
    import pytest
    from bbw import llm
    monkeypatch.setenv("BBW_MAX_TOKENS_CAP", "4096")
    b = llm.OpenAIBackend(base_url="http://x/v1", max_tokens=2048)
    monkeypatch.setattr(b, "_post", lambda body: {"choices": [{"finish_reason": "length", "message": {"content": "{"}}]})
    with pytest.raises(llm.BackendError, match="max_tokens \\(4096\\)"):
        b.ask("reader", "s", "u")


def test_run_spend_cap_shared_through_file(claude, monkeypatch, tmp_path):
    sdk = claude([('{"a": 1}', "end_turn"), ('{"a": 2}', "end_turn")])
    from bbw import llm
    spend = tmp_path / "spend.jsonl"
    monkeypatch.setenv("BBW_SPEND_FILE", str(spend))
    monkeypatch.setenv("BBW_CLAUDE_BUDGET_USD", "0.01")      # one call costs 0.014
    out, _ = llm.AnthropicBackend().ask("reader", "S", "U")
    assert out == {"a": 1} and llm.spent_usd() == pytest.approx(0.014)
    with pytest.raises(llm.BackendError, match="spend cap") as e:
        llm.AnthropicBackend().ask("reader", "S", "U")    # a new process would read the same file
    assert e.value.permanent and len(sdk.seen) == 1
