"""Model backends. Every agent asks for JSON and names its role.

- openai:    any OpenAI-compatible server (bonsai_serve / llama-server on the laptop).
- anthropic: Claude through the official Anthropic SDK. Optional; never chosen automatically.
- file:   a prompt/answer mailbox. Missing answers are written to
          runs/mailbox/pending/<key>.json and the run pauses; an analyst (the
          cloud stand-in) writes runs/mailbox/answers/<key>.json and the run
          resumes from its checkpoint. Answers record who wrote them.

Selection is explicit: BBW_BACKEND=file|openai|anthropic. Every backend gets the same
prompts and its answers go through the same gates. BBW_FALLBACK names a second backend
used ONLY when the first has a technical failure (connection, timeout, server error after
retries). A poor or invalid answer is never a reason to switch: it fails the gates and is
recorded. Every call returns usage (tokens, estimated cost, latency) for the audit trail.
"""
import json, os, re, time, urllib.error, urllib.request
from pathlib import Path

from .util import RUNS, sha256, write_json


class Pending(Exception):
    """An answer is not available yet; the run should pause and resume later."""


class BackendError(Exception):
    """A model call failed. technical=True: the service failed (fallback allowed).
    permanent=True: retrying the same story will not help (refusal, budget, bad key)."""
    def __init__(self, msg, technical=False, permanent=False):
        super().__init__(msg)
        self.technical, self.permanent = technical, permanent


def _extract_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=0)
    return json.loads(text[start:])


class OpenAIBackend:
    def __init__(self, base_url=None, model=None, temperature=0.2, max_tokens=int(os.environ.get("BBW_MAX_TOKENS", "4096"))):
        self.base = (base_url or os.environ.get("BBW_LLM_URL", "http://127.0.0.1:8080/v1")).rstrip("/")
        self.model = model or os.environ.get("BBW_LLM_MODEL", "bonsai-9b")
        self.temperature, self.max_tokens = temperature, max_tokens
        self.name = f"openai:{self.model}"

    def ask(self, role, system, user, schema_hint=None):
        try:
            return self._ask(role, system, user)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise BackendError(f"{self.name}: {e}", technical=True) from e

    def _post(self, body):
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=float(os.environ.get("BBW_LLM_TIMEOUT", "1800"))) as r:
            return json.loads(r.read())

    def _ask(self, role, system, user):
        t0 = time.time()
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": os.environ.get("BBW_THINK", "0") == "1"}}
        out = self._post(body)
        if out["choices"][0].get("finish_reason") == "length":
            # a cut-off answer is never valid JSON, and asking for a repair only cuts it off again:
            # try once with twice the room (BBW_MAX_TOKENS_CAP, default 8192), then fail clearly
            cap = int(os.environ.get("BBW_MAX_TOKENS_CAP", "8192"))
            if body["max_tokens"] < cap:
                body["max_tokens"] = min(cap, body["max_tokens"] * 2)
                out = self._post(body)
            if out["choices"][0].get("finish_reason") == "length":
                raise BackendError(f"{self.name}: {role} answer hit max_tokens ({body['max_tokens']})")
        text = out["choices"][0]["message"]["content"]
        u = out.get("usage") or {}
        meta = {"backend": self.name, "model": self.model, "input_tokens": u.get("prompt_tokens"),
                "output_tokens": u.get("completion_tokens"), "cost_usd": 0.0}
        try:
            return _extract_json(text), {**meta, "latency_s": round(time.time() - t0, 2)}
        except Exception:
            # one repair attempt, then fail loudly (the gate records it)
            body["messages"] += [{"role": "assistant", "content": text},
                                 {"role": "user", "content": REPAIR}]
            out = self._post(body)
            u2 = out.get("usage") or {}
            meta["input_tokens"] = (meta["input_tokens"] or 0) + (u2.get("prompt_tokens") or 0)
            meta["output_tokens"] = (meta["output_tokens"] or 0) + (u2.get("completion_tokens") or 0)
            return _extract_json(out["choices"][0]["message"]["content"]), \
                {**meta, "repaired": True, "latency_s": round(time.time() - t0, 2)}


REPAIR = "That was not valid JSON. Reply with the JSON object only."

# USD per million tokens (input, output), list prices; cost in the audit trail is an estimate.
PRICES = {"claude-opus-5-5": (4.00, 20.00), "claude-sonnet-5-5": (2.00, 10.00), "claude-haiku-5-5": (0.10, 0.50),
          "claude-opus-5": (5.00, 25.00), "claude-sonnet-5": (2.00, 10.00), "claude-opus-4-8": (5.00, 25.00)}


def spent_usd(path=None):
    """Total estimated spend recorded in the shared spend file (BBW_SPEND_FILE), 0 if none."""
    path = path or os.environ.get("BBW_SPEND_FILE")
    if not path or not os.path.exists(path):
        return 0.0
    with open(path) as f:
        return sum(json.loads(line).get("cost_usd", 0) for line in f if line.strip())


def _record_spend(cost, model):
    path = os.environ.get("BBW_SPEND_FILE")
    if path:
        with open(path, "a") as f:
            f.write(json.dumps({"t": time.time(), "model": model, "cost_usd": cost}) + "\n")


class AnthropicBackend:
    """Claude via the official SDK. Key from ANTHROPIC_API_KEY only. Same prompts, same gates.
    BBW_CLAUDE_MODEL (default claude-opus-5-5), BBW_CLAUDE_EFFORT (low|medium|high|xhigh|max,
    default medium), BBW_CLAUDE_MAX_TOKENS (16000), BBW_CLAUDE_TIMEOUT seconds (300),
    BBW_CLAUDE_RETRIES (2, done by the SDK with backoff). BBW_CLAUDE_REFUSAL_FALLBACK=1 lets the
    API answer a refused request with another Claude model (off by default; the answering
    model is recorded either way). BBW_CLAUDE_BUDGET_USD with BBW_SPEND_FILE: a spend cap shared by
    every process writing that file; once the estimated total reaches it, no further call is made
    (the call already in flight can overshoot by its own cost)."""

    def __init__(self):
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise BackendError("BBW_BACKEND=anthropic needs ANTHROPIC_API_KEY in the environment", permanent=True)
        import anthropic  # official SDK, imported only when Claude is selected
        self.sdk = anthropic
        self.client = anthropic.Anthropic(api_key=key, timeout=float(os.environ.get("BBW_CLAUDE_TIMEOUT", "300")),
                                          max_retries=int(os.environ.get("BBW_CLAUDE_RETRIES", "2")))
        self.model = os.environ.get("BBW_CLAUDE_MODEL", "claude-opus-5-5")
        self.effort = os.environ.get("BBW_CLAUDE_EFFORT", "medium")
        self.max_tokens = int(os.environ.get("BBW_CLAUDE_MAX_TOKENS", "16000"))
        self.refusal_fallback = os.environ.get("BBW_CLAUDE_REFUSAL_FALLBACK") == "1"
        self.name = f"anthropic:{self.model}"

    def _call(self, system, messages):
        kw = dict(model=self.model, max_tokens=self.max_tokens, system=system, messages=messages,
                  thinking={"type": "adaptive"}, output_config={"effort": self.effort})
        e = self.sdk
        try:
            if self.refusal_fallback:
                with self.client.beta.messages.stream(**kw, betas=["server-side-fallback-2026-07-01"],
                                                      fallbacks="default") as st:
                    return st.get_final_message()
            with self.client.messages.stream(**kw) as st:
                return st.get_final_message()
        except (e.AuthenticationError, e.PermissionDeniedError, e.NotFoundError, e.BadRequestError) as x:
            raise BackendError(f"{self.name}: {type(x).__name__}: {x}", permanent=True) from x
        except (e.APIConnectionError, e.APITimeoutError, e.RateLimitError, e.InternalServerError) as x:
            raise BackendError(f"{self.name}: {type(x).__name__} after retries: {x}", technical=True) from x
        except e.APIStatusError as x:
            raise BackendError(f"{self.name}: HTTP {x.status_code}: {x}", technical=x.status_code >= 500) from x

    def _usage(self, msg, acc):
        u = msg.usage
        for k in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"):
            acc[k] = acc.get(k, 0) + (getattr(u, k, 0) or 0)
        pin, pout = PRICES.get(msg.model, PRICES.get(self.model, (0, 0)))
        acc["cost_usd"] = round(acc.get("cost_usd", 0) + ((u.input_tokens or 0) * pin + (u.output_tokens or 0) * pout
                                + (getattr(u, "cache_read_input_tokens", 0) or 0) * pin * 0.05
                                + (getattr(u, "cache_creation_input_tokens", 0) or 0) * pin * 1.25) / 1e6, 6)
        acc["answered_by"] = msg.model

    @staticmethod
    def _text(msg):
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    def _guarded_call(self, system, messages, acc):
        budget = os.environ.get("BBW_CLAUDE_BUDGET_USD")
        if budget and spent_usd() >= float(budget):
            raise BackendError(f"{self.name}: spend cap ${float(budget):.2f} reached", permanent=True)
        msg = self._call(system, messages)
        before = acc.get("cost_usd", 0)
        self._usage(msg, acc)
        _record_spend(round(acc["cost_usd"] - before, 6), msg.model)
        return msg

    def ask(self, role, system, user, schema_hint=None):
        t0, acc = time.time(), {}
        messages = [{"role": "user", "content": user}]
        msg = self._guarded_call(system, messages, acc)
        meta = {"backend": self.name, "model": self.model, "effort": self.effort, **acc}
        if msg.stop_reason == "refusal":
            raise BackendError(f"{self.name} declined the {role} request", permanent=True)
        if msg.stop_reason == "max_tokens":
            raise BackendError(f"{self.name}: {role} answer hit max_tokens ({self.max_tokens})", permanent=True)
        text = self._text(msg)
        try:
            return _extract_json(text), {**meta, "latency_s": round(time.time() - t0, 2)}
        except Exception:
            msg2 = self._guarded_call(system, messages + [{"role": "assistant", "content": text},
                                                          {"role": "user", "content": REPAIR}], acc)
            return _extract_json(self._text(msg2)), {**meta, **acc, "repaired": True, "latency_s": round(time.time() - t0, 2)}


class WithFallback:
    """Primary backend; the named fallback answers only after a technical failure. Recorded."""
    def __init__(self, primary, fallback_kind):
        self.primary, self.kind, self.fallback = primary, fallback_kind, None
        self.name = primary.name

    def ask(self, role, system, user, schema_hint=None):
        try:
            return self.primary.ask(role, system, user, schema_hint)
        except BackendError as e:
            if not e.technical:
                raise
            self.fallback = self.fallback or _make(self.kind)
            out, meta = self.fallback.ask(role, system, user, schema_hint)
            return out, {**meta, "fallback_from": self.primary.name, "fallback_reason": str(e)[:300]}


class FileBackend:
    def __init__(self, root=None):
        self.root = Path(root or (RUNS / "mailbox"))
        self.name = "file"

    def ask(self, role, system, user, schema_hint=None):
        key = f"{role}-{sha256(system + '\n' + user)[:16]}"
        ans = self.root / "answers" / f"{key}.json"
        if ans.exists():
            a = json.loads(ans.read_text())
            return a["answer"], {"backend": f"file:{a.get('analyst', 'unknown')}"}
        write_json(self.root / "pending" / f"{key}.json",
                   {"role": role, "system": system, "user": user})
        raise Pending(key)


def _make(kind):
    if kind == "openai":
        return OpenAIBackend()
    if kind == "anthropic":
        return AnthropicBackend()
    if kind == "file":
        return FileBackend()
    raise BackendError(f"unknown backend {kind!r} (file, openai or anthropic)", permanent=True)


def get_backend():
    kind = os.environ.get("BBW_BACKEND", "file")
    fb = os.environ.get("BBW_FALLBACK", "")
    be = _make(kind)
    return WithFallback(be, fb) if fb and fb != kind else be
