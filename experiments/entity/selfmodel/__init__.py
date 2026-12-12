"""Self Model v1: the Python reference for IDENTITY_SPEC.md (store, rules, audit, persistence, card compiler).

Stdlib only. A model never writes here directly: reflection (a model, or the rule stand-in in reflect.py) makes
proposals, and SelfModel.apply() decides applied / clipped / held / rejected and records why."""
from .dims import CONFIGURATIONS, DIMENSIONS, seed_items  # noqa: F401
from .runtime import SelfModel  # noqa: F401
