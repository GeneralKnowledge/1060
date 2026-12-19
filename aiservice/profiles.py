"""Shared profile configuration: which server, which model, which defaults.

A profile names an endpoint and how to talk to it. It never holds a secret: a remote key is read from the environment
variable the profile names (api_key_env), at call time.

Where profiles come from (first found wins):
  1. the path passed to load_profiles(path)
  2. $AI_PROFILES_FILE
  3. config/ai_profiles.toml in this repository
plus the built-in profiles below, which a file can override by name. $AI_PROFILE picks the default profile.

    [profiles.bonsai-9b]
    kind = "openai"                      # OpenAI-compatible /v1/chat/completions (the only kind in this stage)
    server = "serve"                     # serve | llama | generic: which extensions the server is known to accept
    base_url = "http://127.0.0.1:8080/v1"
    model = "bonsai-9b"
    timeout_s = 1800
    max_tokens = 1024
    think = false                        # chat_template_kwargs.enable_thinking
    retries = 1                          # retries after a TECHNICAL failure only (connection, timeout, 503, 5xx)

server = "serve" means the laptop's serve.py: activity/1.0 fields (request_id, priority, conversation, keep, ...) are
sent when the caller gives them. Other servers never get them (llama-server ignores unknown fields today, an OpenAI
endpoint may reject them).
"""
from __future__ import annotations

import dataclasses
import os
import tomllib
from pathlib import Path

from .errors import AIServiceError

REPO = Path(__file__).resolve().parents[1]
DEFAULT_FILE = REPO / "config" / "ai_profiles.toml"
SERVERS = ("serve", "llama", "generic")
KINDS = ("openai",)   # "anthropic" is a later stage (fallback); refused until it exists


@dataclasses.dataclass(frozen=True)
class Profile:
    name: str
    base_url: str
    model: str
    kind: str = "openai"
    server: str = "generic"
    timeout_s: float = 600.0
    max_tokens: int = 1024
    temperature: float = 0.0
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    think: bool = False
    retries: int = 0
    retry_backoff_s: float = 2.0
    api_key_env: str = ""
    price_in_per_mtok: float = 0.0     # USD per million tokens, for the cost estimate in call records
    price_out_per_mtok: float = 0.0
    extra_body: dict = dataclasses.field(default_factory=dict)   # sent as-is (e.g. {"min_p": 0.05})

    def __post_init__(self):
        if self.kind not in KINDS:
            raise AIServiceError("config", f"profile {self.name}: kind {self.kind!r} is not available yet "
                                           f"(this stage has {', '.join(KINDS)})")
        if self.server not in SERVERS:
            raise AIServiceError("config", f"profile {self.name}: server must be one of {', '.join(SERVERS)}")
        if not self.base_url.startswith(("http://", "https://")):
            raise AIServiceError("config", f"profile {self.name}: base_url must start with http:// or https://")
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))

    @property
    def root_url(self) -> str:
        """The server root (for /health, /v1/cancel): base_url without a trailing /v1."""
        return self.base_url.removesuffix("/v1")

    def api_key(self) -> str | None:
        if not self.api_key_env:
            return None
        key = os.environ.get(self.api_key_env)
        if not key:
            raise AIServiceError("config", f"profile {self.name}: ${self.api_key_env} is not set")
        return key

    def replace(self, **kw) -> Profile:
        return dataclasses.replace(self, **kw)

    def public(self) -> dict:
        """The profile as recorded in call records and readiness reports (no secrets: only the variable's name)."""
        d = dataclasses.asdict(self)
        d.pop("extra_body", None)
        return d


BUILTIN = {
    "local-serve": Profile("local-serve", "http://127.0.0.1:8080/v1", "bonsai-9b", server="serve", timeout_s=1800),
    "local-llama": Profile("local-llama", "http://127.0.0.1:8080/v1", "bonsai-9b", server="llama", timeout_s=1800),
}
DEFAULT_PROFILE = "local-serve"

_FIELDS = {f.name for f in dataclasses.fields(Profile)}


def parse_profiles(data: dict, source: str = "<dict>") -> dict[str, Profile]:
    out = {}
    for name, raw in (data.get("profiles") or {}).items():
        if not isinstance(raw, dict):
            raise AIServiceError("config", f"{source}: profiles.{name} must be a table")
        for k in ("api_key", "key", "token"):   # a secret in a profile file is refused outright
            if k in raw:
                raise AIServiceError("config", f"{source}: profiles.{name}: put the key in an environment variable "
                                               "and name it in api_key_env")
        unknown = set(raw) - _FIELDS
        if unknown:
            raise AIServiceError("config", f"{source}: profiles.{name}: unknown field(s) {', '.join(sorted(unknown))}")
        try:
            out[name] = Profile(name=name, **{k: v for k, v in raw.items() if k != "name"})
        except TypeError as e:
            raise AIServiceError("config", f"{source}: profiles.{name}: {e}") from e
    return out


def load_profiles(path: str | os.PathLike | None = None) -> dict[str, Profile]:
    profiles = dict(BUILTIN)
    p = Path(path) if path else Path(os.environ["AI_PROFILES_FILE"]) if os.environ.get("AI_PROFILES_FILE") else DEFAULT_FILE
    if path or os.environ.get("AI_PROFILES_FILE"):
        if not p.exists():
            raise AIServiceError("config", f"profile file {p} does not exist")
    if p.exists():
        with open(p, "rb") as f:
            try:
                data = tomllib.load(f)
            except tomllib.TOMLDecodeError as e:
                raise AIServiceError("config", f"{p}: {e}") from e
        profiles.update(parse_profiles(data, str(p)))
    return profiles


def get_profile(name: str | None = None, path=None, **overrides) -> Profile:
    """The named profile ($AI_PROFILE, else local-serve), with keyword overrides (e.g. base_url from a CLI flag)."""
    profiles = load_profiles(path)
    name = name or os.environ.get("AI_PROFILE") or DEFAULT_PROFILE
    if name not in profiles:
        raise AIServiceError("config", f"unknown profile {name!r} (have: {', '.join(sorted(profiles))})")
    prof = profiles[name]
    overrides = {k: v for k, v in overrides.items() if v is not None}
    return prof.replace(**overrides) if overrides else prof
