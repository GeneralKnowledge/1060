"""Adapters for outside sources (see ../evidence.py). Raw files are fetched into
the cache by `fetch()` in each module; nothing here ships source data."""

from .domesday import DomesdayAdapter
from .gough import GoughAdapter

ADAPTERS = {a.id: a for a in (DomesdayAdapter, GoughAdapter)}
