"""One error type for every model call, with a kind that callers can act on.

technical=True means the service failed (connection, timeout, overload, server error). Only a technical failure may be
retried or sent to a fallback profile. A poor answer (bad JSON, invalid tool call, cut off at max_tokens) is never
technical: it is a result, recorded as such, and switching model would hide it.
"""
from __future__ import annotations

# kind -> technical
KINDS = {
    "connection": True,        # could not connect / connection dropped
    "timeout": True,           # no answer within the profile's timeout
    "server_busy": True,       # 503 (serve.py: no agent free / queue full)
    "server_error": True,      # 5xx other than 503, or an engine error
    "cancelled": False,        # 409 (serve.py: the request was cancelled by POST /v1/cancel)
    "invalid_request": False,  # 400 / 413 / 404: the request itself is wrong
    "auth": False,             # 401 / 403
    "bad_response": False,     # 2xx but not a chat completion we can read
    "length": False,           # the answer was cut off at max_tokens (structured output only)
    "invalid_json": False,     # structured output: no JSON object in the answer
    "schema_mismatch": False,  # structured output: JSON that breaks the requested schema
    "invalid_tool_call": False,  # a tool call we can't read, for an unknown tool, or with arguments that break its schema
    "config": False,           # profile/config problem (unknown profile, missing key variable)
}


class AIServiceError(Exception):
    def __init__(self, kind: str, message: str, *, status: int | None = None, request_id: str | None = None,
                 record=None, text: str | None = None):
        if kind not in KINDS:
            raise ValueError(f"unknown error kind {kind!r}")
        super().__init__(message)
        self.kind, self.status, self.request_id = kind, status, request_id
        self.record = record      # the CallRecord of the failed call, when one was made
        self.text = text          # the raw answer, for structured/tool failures (never logged by this package)

    @property
    def technical(self) -> bool:
        return KINDS[self.kind]

    def __repr__(self):
        return f"AIServiceError({self.kind!r}, {str(self)!r})"
