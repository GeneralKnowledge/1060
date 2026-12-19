"""BBW's OpenAI backend on the shared client (same contract as bbw/bbw/llm.py OpenAIBackend on branch qor2th).

Kept from BBW: JSON-object answers; a cut-off answer is retried ONCE with twice the room (up to max_tokens_cap), then
fails; an unreadable answer gets ONE repair turn; only technical failures are marked technical (BBW's fallback rule);
meta has backend, model, input_tokens, output_tokens, cost_usd, latency_s (+ repaired).
New: meta also carries call_id and request_id, and every call (including failures) reaches the record sink.
Deliberate differences from BBW's own backend (found by tests/aiservice/test_adapters.py):
  - an HTTP 4xx (bad request, auth) is NOT technical here. BBW's backend counts every HTTPError as technical (it is a
    URLError subclass), so a malformed request would go to BBW_FALLBACK, against BBW's own rule.
  - input/output tokens include the cut-off attempt that was retried; BBW's backend reports only the last attempt.

error_factory builds BBW's own exception, so BBW code keeps catching BackendError:
    OpenAIBackendShared(profile, error_factory=lambda msg, technical: BackendError(msg, technical=technical))
"""
from __future__ import annotations

import time

from ..client import ModelClient
from ..errors import AIServiceError

REPAIR = "That was not valid JSON. Reply with the JSON object only."   # BBW's wording


class OpenAIBackendShared:
    def __init__(self, profile, sink=None, max_tokens=4096, max_tokens_cap=8192, temperature=0.2, think=False,
                 error_factory=None):
        self.client = ModelClient(profile, sink=sink)
        self.model = profile.model
        self.name = f"openai:{profile.model}"
        self.max_tokens, self.cap, self.temperature, self.think = max_tokens, max_tokens_cap, temperature, think
        self.error_factory = error_factory or (lambda msg, technical: AIServiceError(
            "server_error" if technical else "bad_response", msg))

    def ask(self, role, system, user, schema_hint=None):
        t0 = time.time()
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        mt, tokens_in, tokens_out = self.max_tokens, 0, 0
        while True:
            try:
                r = self.client.chat(msgs, json_object=True, max_tokens=mt, temperature=self.temperature,
                                     think=self.think, repair=True, repair_prompt=REPAIR,
                                     tags={"app": "bbw", "role": role})
                break
            except AIServiceError as e:
                rec = e.record
                tokens_in += (rec.prompt_tokens or 0) if rec else 0
                tokens_out += (rec.completion_tokens or 0) if rec else 0
                if e.kind == "length" and mt < self.cap:
                    mt = min(self.cap, mt * 2)
                    continue
                if e.kind == "length":
                    raise self.error_factory(f"{self.name}: {role} answer hit max_tokens ({mt})", False) from e
                raise self.error_factory(f"{self.name}: {e}", e.technical) from e
        rec = r.record
        meta = {"backend": self.name, "model": self.model,
                "input_tokens": tokens_in + (rec.prompt_tokens or 0),
                "output_tokens": tokens_out + (rec.completion_tokens or 0),
                "cost_usd": rec.cost_usd, "latency_s": round(time.time() - t0, 2),
                "call_id": rec.call_id, "request_id": rec.request_id}
        if rec.repaired:
            meta["repaired"] = True
        return r.data, meta
