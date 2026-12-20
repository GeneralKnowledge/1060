"""Adapters for outside sources (see ../evidence.py). Raw files are fetched into
the cache by `fetch()` in each module; nothing here ships source data."""

from .analogue import AnalogueAdapter
from .domesday import DomesdayAdapter
from .gough import GoughAdapter
from .inland import InlandAdapter
from .markets import MarketsAdapter
from .poms import PomsAdapter

ADAPTERS = {a.id: a for a in (DomesdayAdapter, GoughAdapter, PomsAdapter, MarketsAdapter, InlandAdapter, AnalogueAdapter)}
