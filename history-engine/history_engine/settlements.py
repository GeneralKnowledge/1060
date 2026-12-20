"""Settlements, manors and households: land, livestock, food, rents, debts and
obligations, stepped one harvest at a time.

This layer keeps state and emits signals. It decides nothing: People &
Journeys turns signals into choices and calls `apply`. People belong to People
& Journeys too; a household lists their person ids and this layer only counts
mouths and hands.

Every signal and every fact it cites has a stable id, so a decision can be
traced back to world state, a chance draw or an engine event. Weather is one
draw per region and year from the world seed alone, so two timelines that
share a seed share their weather.

Numbers not loaded from a source are inferred estimates with low/typical/high
ranges and their basis (PARAMS, HOLDING). `from_domesday` keeps the recorded
household counts; `typical_village` builds a stand-in from national Domesday
shares and says so.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field

PARAMS = {
    "grain_need_kg_per_person": ((200, 250, 300), "kg grain equivalent per person per year, household average across ages",
                                 "about 2,000 kcal a day mostly from bread and ale; general medieval diet estimates"),
    "yield_kg_per_acre": ((150, 270, 400), "kg gross per sown acre, mixed grains, normal year",
                          "about 8-12 bushels an acre in manorial accounts (BAHS yields start 1211; earlier is extrapolated)"),
    "seed_kg_per_acre": ((45, 55, 70), "kg kept back as seed per sown acre", "about 2 bushels an acre"),
    "fallow_share": ((0.33, 0.4, 0.5), "share of arable left fallow", "two- and three-field rotations"),
    "household_size": ((3.5, 4.5, 5.0), "people per household when no person list is given", "common Domesday multipliers"),
    "tithe_share": ((0.08, 0.1, 0.1), "share of gross harvest to the church", "tithe, often not fully paid"),
    "render_share": ((0.0, 0.05, 0.1), "rent owed at Michaelmas, as a share of a NORMAL year's gross (fixed, so it bites in bad years)",
                     "renders and money rents fixed by custom"),
    "week_work_days": ((1, 2, 3), "days a week a villein household works the demesne", "labour services"),
    "demesne_share": ((0.25, 0.33, 0.45), "share of a manor's arable in demesne", "Domesday demesne ploughs vs men's ploughs"),
    "acres_per_ploughland": ((60, 120, 160), "arable acres per Domesday ploughland or team", "the notional 120-acre carucate"),
    "ox_price_kg_grain": ((150, 250, 400), "grain equivalent of one ox", "ox about 2-3 shillings, wheat a few pence a bushel"),
    "worker_share": ((0.35, 0.45, 0.55), "share of a household's people who can do full field work", "adults of working age"),
    "acres_per_worker": ((8, 12, 16), "sown acres one full worker can plough, sow and reap in a year, sharing a team",
                         "model estimate; a 30-acre virgate (18 sown) kept by two adults"),
    "labour_returns": ((0.75, 0.85, 0.95), "exponent on a household's workers: the second and third worker add less than the first",
                       "model estimate; shared team, one holding, fixed tasks"),
    "hand_acres": ((0.5, 1.0, 1.5), "sown acres a worker can dig by spade with no ox", "model estimate"),
    "outside_help": ((0.5, 1.0, 1.0), "share of a holding's first-year labour gap made up by kin, neighbours and hired hands",
                     "inferred: holdings were sized to what a family worked with help (team sharing, harvest hands); "
                     "fixed at the first harvest, shrinks with the household's own workers"),
    "storage_loss": ((0.1, 0.15, 0.25), "share of grain carried over a year lost to rot, rats and damp", "general estimates for barn storage"),
    "cash_needs_kg": ((150, 300, 500), "grain a household sells each year for clothes, iron, salt, geld and fees",
                      "Dyer's peasant budgets (c.1300, applied earlier as an inference)"),
    "wage_kg_per_day": ((2, 3, 4), "grain paid per day of hired work on the demesne", "harvest wages about 1-2d a day"),
    "lord_reserve_years": ((0.5, 1.0, 1.5), "years of wages and slaves' food a lord's reeve keeps; the rest goes to the lord",
                           "inferred; the demesne surplus is the lord's income, not a village reserve"),
    "store_cap_years": ((1.0, 1.5, 2.0), "years of food a household keeps as grain; the rest is sold into goods",
                        "barn space and spoilage; surplus went to market"),
    "goods_wear": ((0.2, 0.35, 0.5), "share of a household's goods used up, worn out or paid away each year",
                   "repairs, clothes, fines, entry fines, dowries; lay subsidy chattels c.1300 (villeins mostly 10-30s) "
                   "imply most surplus did not accumulate"),
    "resale_share": ((0.5, 0.6, 0.75), "grain got back per kg of goods sold in a hungry year", "distress sales at bad prices"),
    "hired_days": ((40, 80, 120), "days a year a bordar or cottar household works for wages", "smallholders lived partly by wage work"),
}
# +1: a higher value leaves households better off; -1: worse off. Used by the
# "lean" and "easy" picks, which set every value to its hard or easy end at once.
GOOD_WHEN_HIGH = {"grain_need_kg_per_person": -1, "yield_kg_per_acre": 1, "seed_kg_per_acre": -1, "fallow_share": -1,
                  "household_size": -1, "tithe_share": -1, "render_share": -1, "week_work_days": -1,
                  "demesne_share": -1, "acres_per_ploughland": 1, "ox_price_kg_grain": 1, "storage_loss": -1,
                  "cash_needs_kg": -1, "store_cap_years": 1, "worker_share": 1, "acres_per_worker": 1, "outside_help": 1, "labour_returns": 1, "hand_acres": 1, "resale_share": 1, "goods_wear": -1, "wage_kg_per_day": 1, "hired_days": 1, "lord_reserve_years": 1}
HOLDING = {"villein": (15, 30, 40), "free": (10, 20, 40), "bordar": (3, 5, 10), "cottar": (1, 2, 5),
           "slave": (0, 0, 0), "priest": (10, 15, 30), "smith": (2, 5, 10), "lord": (0, 0, 0)}
LIVESTOCK = {"villein": (1, 2, 4), "free": (1, 2, 4), "bordar": (0, 1, 2), "cottar": (0, 0, 1), "slave": (0, 0, 0),
             "priest": (0, 1, 2), "smith": (0, 1, 1), "lord": (0, 0, 0)}   # oxen (inferred: a team of 8 shared by 2-4 villeins)
CLASS_ALIASES = {"villans": "villein", "villagers": "villein", "villeins": "villein", "smallholders": "bordar",
                 "bordars": "bordar", "cottagers": "cottar", "cottars": "cottar", "slaves": "slave", "serfs": "slave",
                 "freemen": "free", "free men": "free", "sokemen": "free", "priests": "priest", "smiths": "smith",
                 "free": "free", "freeman": "free", "sokeman": "free"}
DOMESDAY_SHARES = {"villein": 0.41, "bordar": 0.29, "cottar": 0.03, "slave": 0.10, "free": 0.17}
WEATHER = (("failure", 0.5, 0.05), ("poor", 0.75, 0.15), ("normal", 1.0, 0.6), ("good", 1.2, 0.2))
MICHAELMAS = 9
PLOUGH_MONTHS = (3, 4, 10, 11)    # spring and autumn ploughing and sowing
HARVEST_MONTHS = (8, 9)
TEAM_OXEN = 8
AGE_CAPACITY = ((0, 0.0), (7, 0.15), (10, 0.35), (14, 0.7), (18, 1.0), (45, 0.9), (55, 0.7), (65, 0.4), (75, 0.15))


def person_capacity(age: float | None, health: float = 1.0, skill: float = 0.0) -> float:
    """One person's field work as a share of a full adult worker (model estimate):
    an age curve (children help from about seven, full from eighteen, falling
    after forty-five), times health (0 bedridden .. 1 well), plus skill (0 .. 0.25,
    an experienced ploughman or reaper). The village supplies age, health and skill."""
    a = 30.0 if age is None else float(age)
    cap = 0.0
    for lo, c in AGE_CAPACITY:
        if a >= lo:
            cap = c
    return round(max(0.0, cap * max(0.0, min(1.0, health)) * (1 + max(0.0, min(0.25, skill)))), 3)


DAYS_PER_ACRE = 5          # model: days of work per sown acre a year (plough, sow, harrow, reap, carry)


def param(name: str, pick: str = "typical", rng: random.Random | None = None) -> float:
    """pick: typical, low, high, draw (needs rng), or lean / easy (every value at
    its hard / easy end for households, see GOOD_WHEN_HIGH)."""
    lo, mid, hi = PARAMS[name][0]
    if pick == "draw" and rng is not None:
        return rng.triangular(lo, hi, mid)
    if pick in ("lean", "easy"):
        good = GOOD_WHEN_HIGH.get(name, 1) > 0
        return hi if (pick == "easy") == good else lo
    return {"low": lo, "typical": mid, "high": hi}[pick]


def _rng_val(rng, rngs, pick):
    lo, mid, hi = rngs
    if pick == "draw" and hi > lo:
        return rng.triangular(lo, hi, mid)
    return {"low": lo, "high": hi}.get(pick, mid)


@dataclass
class Obligation:
    to: str
    kind: str                  # render | labour | tithe | debt | arrears
    amount: float              # kg grain (labour: days a year)
    due_year: int | None = None
    due_month: int = MICHAELMAS
    id: str = ""
    note: str = ""
    causes: list = field(default_factory=list)   # record ids of why it exists (a shortage, a death, a seized ox ...)


@dataclass
class Household:
    id: str
    settlement: str
    cls: str
    members: float                     # used when `people` is empty
    land_acres: float
    livestock: float = 0.0             # oxen
    store_kg: float = 0.0
    goods_kg: float = 0.0              # surplus sold into coin, animals and goods (grain equivalent)
    workers: float | None = None       # full field workers; None = members x worker_share
    last_short: dict | None = None     # {id, year, causes}: the latest shortage signal, for a loan's causes
    labour_causes: list = field(default_factory=list)   # [{id, act, text}] what took workers or oxen (cited by labour_short)
    reported: float | None = None      # this year's work_done (full-worker equivalents on its own land); used once
    team_acres: float = 0.0            # acres ploughed this year by another household's team (plough_share); used once
    crew: list | None = None           # [{person, capacity, away_months}] from the village; replaces the head count
    labour0: float | None = None       # own sown-acre capacity at the first harvest (sets the outside help's scale)
    help_acres: float | None = None    # sown acres kin, neighbours and hired hands work while labour0 is there
    people: list = field(default_factory=list)   # People & Journeys person ids
    obligations: list = field(default_factory=list)
    status: str = "inferred"
    basis: str = ""

    def labour(self, share: float, months: tuple | None = None) -> float:
        """Full-worker equivalents. A crew (people with capacities) wins over a
        reported `workers`, which wins over the head count x share. With
        `months`, a crew member counts only for the months they are at home."""
        if self.crew is not None:
            tot = 0.0
            for c in self.crew:
                away = set(c.get("away_months") or ())
                here = 1.0 if not months else sum(m not in away for m in months) / len(months)
                tot += float(c.get("capacity", 1.0)) * here
            return tot
        return self.workers if self.workers is not None else self.mouths() * share

    def mouths(self) -> float:
        """People eating from this store. With a person list the count follows
        the list (members is kept in step by move_person / migrate)."""
        return float(len(self.people)) if self.people else self.members


@dataclass
class Settlement:
    id: str
    name: str
    node: str | None = None
    region: str = "england"
    lon: float | None = None
    lat: float | None = None
    holder: str | None = None
    demesne_acres: float = 0.0
    lord_store_kg: float = 0.0
    damaged_share: float = 0.0         # fields damaged this year (foraging, war)
    labour0: float | None = None       # demesne labour (villeins' and slaves' workers) when first harvested
    demesne_days: float | None = None  # week-work days actually done this year, if the village reports them
    households: list = field(default_factory=list)
    recorded: dict = field(default_factory=dict)    # source figures kept as given
    source: str = ""
    status: str = "inferred"
    note: str = ""


def _household(s: Settlement, n: int, cls: str, rng, pick) -> Household:
    land = _rng_val(rng, HOLDING.get(cls, (0, 2, 5)), pick)
    members = param("household_size", pick, rng)
    hh = Household(f"{s.id}:h{n:03d}", s.id, cls, round(members, 2), round(land, 1),
                   livestock=round(_rng_val(rng, LIVESTOCK.get(cls, (0, 0, 1)), pick), 1),
                   basis=f"holding {HOLDING.get(cls)} acres, oxen {LIVESTOCK.get(cls)} for {cls} (inferred)")
    hh.store_kg = round(hh.mouths() * param("grain_need_kg_per_person") / 2, 1)      # half a year in hand (inferred)
    if s.holder and cls not in ("slave", "lord"):
        hh.obligations.append(Obligation(s.holder, "render", 0.0, id=f"{hh.id}:render", note="share of gross at Michaelmas"))
        if cls == "villein":
            hh.obligations.append(Obligation(s.holder, "labour", param("week_work_days") * 52, id=f"{hh.id}:labour",
                                             note="week-work on the demesne"))
    hh.obligations.append(Obligation("church", "tithe", 0.0, id=f"{hh.id}:tithe", note="share of gross"))
    return hh


def build_settlement(sid: str, name: str, counts: dict, node: str | None = None, holder: str | None = None,
                     source: str = "", status: str = "inferred", pick: str = "typical", seed: int = 0,
                     region: str = "england", lon=None, lat=None, arable_acres: float | None = None,
                     tenant_acres: float | None = None, demesne_acres: float | None = None) -> Settlement:
    """A settlement from household counts by class. Households get stable ids
    (`{sid}:h001` ...). With `arable_acres` (e.g. from ploughlands) tenant
    holdings are scaled to fit it less the demesne share; with `tenant_acres`
    and/or `demesne_acres` (e.g. from the men's and the lord's plough teams)
    those are used as given. Otherwise HOLDING ranges are used."""
    rng = random.Random(f"{sid}:{seed}")
    s = Settlement(sid, name, node, region, lon, lat, holder, source=source, status=status)
    n = 0
    for cls in sorted(counts):
        for _ in range(int(counts[cls])):
            n += 1
            s.households.append(_household(s, n, cls, rng, pick))
    tenant = sum(h.land_acres for h in s.households)
    d = param("demesne_share", pick, rng)
    if tenant_acres is not None or demesne_acres is not None:
        if tenant_acres and tenant:
            f = tenant_acres / tenant
            for h in s.households:
                h.land_acres = round(h.land_acres * f, 1)
                h.basis += f"; scaled x{f:.2f} to the men's plough teams"
            tenant = tenant_acres
        s.demesne_acres = round(demesne_acres if demesne_acres is not None else tenant * d / (1 - d), 1)
        return s
    if arable_acres and tenant:
        f = arable_acres * (1 - d) / tenant
        for h in s.households:
            h.land_acres = round(h.land_acres * f, 1)
            h.basis += f"; scaled x{f:.2f} to the recorded arable"
        tenant = arable_acres * (1 - d)
    s.demesne_acres = round(tenant * d / (1 - d), 1)
    return s


def typical_village(sid: str, name: str, households: int = 25, node: str | None = None, holder: str | None = "lord",
                    seed: int = 0) -> Settlement:
    """Stand-in from national Domesday shares (Darby). Never a record of a real place."""
    counts, left = {}, households
    for cls, share in sorted(DOMESDAY_SHARES.items(), key=lambda kv: -kv[1]):
        counts[cls] = min(left, round(households * share))
        left -= counts[cls]
    counts["villein"] += left
    s = build_settlement(sid, name, counts, node, holder, source="Domesday national shares (Darby)", seed=seed)
    s.note = "typical village built from national shares, not a recorded place"
    return s


DOMESDAY_CLASS = {"villagers": "villein", "smallholders": "bordar", "cottagers": "cottar", "slaves": "slave",
                  "freemen": "free", "freeMen": "free", "priests": "priest", "smiths": "smith", "burgesses": "free",
                  "frenchmen": "free", "englishmen": "free", "riders": "free", "menAtArms": "free",
                  "ploughmen": "cottar", "swineherds": "bordar", "beekeepers": "bordar", "fishermen": "bordar"}


def _dom_val(r: dict | None, *keys):
    if not r:
        return None
    d = r.get("data") or {}
    for k in keys:
        if d.get(k) is not None:
            return d[k]
    o = r.get("object")
    try:
        return float(o) if o not in ("", None) else None
    except (TypeError, ValueError):
        return None


def from_domesday(records_path: str, place_ids: list | None = None, graph=None, seed: int = 0, pick: str = "typical",
                  year: int = 1066, near: tuple | None = None, within_km: float | None = None,
                  entities_path: str | None = None) -> list:
    """Settlements from the evidence adapter's Domesday records (build/evidence/dom/
    records.jsonl; subjects dom:place:{id}). Pick places by id, or every place
    within `within_km` of `near` (lon, lat).

    Kept as recorded (status verified, 1086): households by class, plough teams,
    ploughlands, annual values, holders. Inferred: the 1086 households standing
    for 1066 (the 1066 holder is used when year < 1086), holding sizes, members,
    stores, and arable from ploughlands (or teams) x acres per ploughland. Places
    with only an estimated dwelling count become typical-shares villages of that
    size, marked inferred."""
    from .routes import km_between
    want = None
    if place_ids is not None:
        want = {str(p) if str(p).startswith("dom:place:") else f"dom:place:{p}" for p in place_ids}
    rec: dict = {}
    with open(records_path) as f:
        for line in f:
            r = json.loads(line)
            sub = r.get("subject", "")
            if not sub.startswith("dom:place:") or (want is not None and sub not in want):
                continue
            rec.setdefault(sub, {}).setdefault(r["predicate"], []).append(r)
    if near is not None and within_km is not None:
        keep = {}
        for sub, preds in rec.items():
            loc = (preds.get("located_at") or [{}])[0].get("location") or {}
            if loc.get("lon") is not None and km_between(near, (loc["lon"], loc["lat"])) <= within_km:
                keep[sub] = preds
        rec = keep
    names = {}
    if entities_path:
        with open(entities_path) as f:
            for line in f:
                e = json.loads(line)
                if e.get("id", "").startswith(("dom:place:", "dom:holder:")):
                    names[e["id"]] = e.get("name")
    out = []
    for sid in sorted(rec, key=lambda s: int(s.rsplit(":", 1)[1]) if s.rsplit(":", 1)[1].isdigit() else 0):
        preds = rec[sid]
        loc = (preds.get("located_at") or [{}])[0].get("location") or {}
        hh = (preds.get("households") or [None])[0]
        by = ((hh or {}).get("data") or {}).get("by_class") or {}
        counts = {}
        for k, v in by.items():
            cls = DOMESDAY_CLASS.get(k) or CLASS_ALIASES.get(k.lower())
            if cls and v:
                counts[cls] = counts.get(cls, 0) + int(round(float(v)))
        status, note = "verified", "households recorded in 1086"
        if not counts:
            est = _dom_val((preds.get("dwellings_estimated") or [None])[0], "value")
            if not est:
                continue
            n, left = int(round(est)), int(round(est))
            for cls, share in sorted(DOMESDAY_SHARES.items(), key=lambda kv: -kv[1]):
                counts[cls] = min(left, round(n * share))
                left -= counts[cls]
            counts["villein"] += left
            status, note = "inferred", "no usable household figure: the source's dwelling estimate split by national shares"
        pl = _dom_val((preds.get("ploughlands") or [None])[0], "value")
        teams = _dom_val((preds.get("plough_teams") or [None])[0], "total")
        tr = ((preds.get("plough_teams") or [{}])[0].get("data") or {})
        acres = param("acres_per_ploughland", pick)
        men, lord = tr.get("men"), tr.get("lord")
        split = teams and (men or lord) is not None
        units = pl or teams
        arable = units * acres if units and not split else None
        t_acres = men * acres if split and men else None          # land under the men's ploughs in 1086
        d_acres = lord * acres if split and lord is not None else None

        def first(pred):
            rs = sorted(preds.get(pred) or [], key=lambda r: (r.get("data") or {}).get("rank_in_place", 9))
            return rs[0]["object"] if rs else None
        h1066, h1086 = first("held_by"), first("tenant") or first("tenant_in_chief")
        holder = (h1066 or h1086) if year < 1086 else (h1086 or h1066)
        holder_basis = ("lord in 1066 (recorded)" if holder == h1066 and h1066 else
                        "holder in 1086 (recorded)" + ("; no 1066 lord recorded, used for 1066 (inferred)" if year < 1086 else "")
                        if holder else "none recorded")
        lon, lat = loc.get("lon"), loc.get("lat")
        node = graph.nearest(lon, lat) if graph is not None and lon is not None else None
        values = {(r.get("data") or {}).get("when"): _dom_val(r, "value") for r in preds.get("annual_value") or []}
        s = build_settlement(sid, names.get(sid) or sid, counts, node, holder, source="dom", status=status,
                             pick=pick, seed=seed, lon=lon, lat=lat, arable_acres=arable,
                             tenant_acres=t_acres, demesne_acres=d_acres)
        s.recorded = {"holder_basis": holder_basis, "households": _dom_val(hh, "total"), "by_class": by, "ploughlands": pl, "plough_teams": teams,
                      "annual_value_pence": values,
                      "livestock": _dom_val((preds.get("livestock") or [None])[0], "counts"),
                      "holders": {p: [r["object"] for r in preds.get(p) or []]
                                  for p in ("held_by", "tenant_in_chief", "tenant")},
                      "records": sorted({(r.get("data") or {}).get("record") for p in preds.values() for r in p} - {None})}
        s.note = (f"{note}; " + ("1086 figures stand for 1066 (inferred); " if year < 1086 else "")
                  + ("arable from the lord's and the men's plough teams" + ("" if t_acres else " (no men's teams: holdings from ranges)")
                     if split else f"arable from {'ploughlands' if pl else 'plough teams' if teams else 'holding ranges'}") + "; "
                  "holding sizes, household members and stores inferred")
        out.append(s)
    return out


class Economy:
    """Settlements, weather, debts and the signal log for one timeline."""

    def __init__(self, seed: int = 0, weather: dict | None = None, graph=None, pick: str = "typical",
                 keep_signals: bool = True):
        self.seed = seed
        self.keep_signals = keep_signals        # False: step_harvest returns signals but does not keep them
        self._seq = 0                           # numbers actions and loans
        self._undo: list = []                   # levy losses since the last mark(), for restore()
        self.market_book = None                 # markets.MarketBook, once add_markets is called
        self.pick = pick                         # low / typical / high for every PARAMS value
        self.settlements: dict[str, Settlement] = {}
        self.weather = dict(weather or {})       # (year, region) -> quality name, from a source
        self.graph = graph
        self.log: list = []
        self._hh_counter: dict = {}
        # roster(household_id, year) -> [{person, age, health?, skill?, away_months?, cause?}] or None:
        # the village's own people, read at every harvest so labour follows who actually lives and works there
        self.roster = None

    # -- state ----------------------------------------------------------------
    def add(self, s: Settlement) -> Settlement:
        self.settlements[s.id] = s
        self._hh_counter[s.id] = len(s.households)
        return s

    def household(self, hid: str) -> Household:
        sid = hid.rsplit(":h", 1)[0]
        return next(h for h in self.settlements[sid].households if h.id == hid)

    def create_household(self, settlement: str, cls: str, people: list, land_acres: float = 0.0,
                         livestock: float = 0.0, store_kg: float = 0.0) -> Household:
        s = self.settlements[settlement]
        self._hh_counter[settlement] = self._hh_counter.get(settlement, len(s.households)) + 1
        hid = f"{settlement}:h{self._hh_counter[settlement]:03d}"
        take = min(land_acres, s.demesne_acres)
        s.demesne_acres -= take
        h = Household(hid, settlement, cls, float(len(people)), take, livestock=livestock, store_kg=store_kg,
                      people=list(people),
                      status="generated", basis="created by a decision; land taken from the demesne")
        if s.holder and cls not in ("slave", "lord"):
            h.obligations.append(Obligation(s.holder, "render", 0.0, id=f"{hid}:render"))
        h.obligations.append(Obligation("church", "tithe", 0.0, id=f"{hid}:tithe"))
        s.households.append(h)
        return h

    def move_person(self, person: str, src: str | None, dst: str | None):
        if src:
            h = self.household(src)
            if person in h.people:
                h.people.remove(person)
                h.members = float(len(h.people))
        if dst:
            d = self.household(dst)
            if not d.people and d.members:
                d.members += 1                   # a household counted, not listed: one more mouth
            d.people.append(person)
            if len(d.people) > 1 or d.status == "generated":
                d.members = max(d.members, float(len(d.people)))

    # -- weather --------------------------------------------------------------
    def harvest_quality(self, year: int, region: str) -> dict:
        fid = f"fact:harvest:{region}:{year}"
        if (year, region) in self.weather:
            name = self.weather[(year, region)]
            return {"id": fid, "quality": name, "mult": dict((w[0], w[1]) for w in WEATHER)[name], "how": "given"}
        rng = random.Random(f"weather:{self.seed}:{region}:{year}")    # world seed only: shared across timelines
        x, acc = rng.random(), 0.0
        for name, mult, p in WEATHER:
            acc += p
            if x <= acc:
                return {"id": fid, "quality": name, "mult": mult, "how": "chance draw"}
        return {"id": fid, "quality": "normal", "mult": 1.0, "how": "chance draw"}

    # -- the year ---------------------------------------------------------------
    def step_harvest(self, year: int) -> list[dict]:
        """One harvest (at Michaelmas). Signals: shortage (months of food left),
        surplus, rent_unpaid, debt_due (with overdue months), labour_short (acres left unsown for want of
        workers), lord_income, lord_short."""
        pk = self.pick
        need = param("grain_need_kg_per_person", pk)
        yld, seedkg = param("yield_kg_per_acre", pk), param("seed_kg_per_acre", pk)
        fallow, tithe, render = param("fallow_share", pk), param("tithe_share", pk), param("render_share", pk)
        loss, cash = param("storage_loss", pk), param("cash_needs_kg", pk)
        wage, days = param("wage_kg_per_day", pk), param("hired_days", pk)
        wear = param("goods_wear", pk)
        wshare, per_worker = param("worker_share", pk), param("acres_per_worker", pk)
        helpshare = param("outside_help", pk)
        out = []
        for s in self.settlements.values():
            w = self.harvest_quality(year, s.region)
            wfact = {"id": w["id"], "text": f"harvest {year} in {s.region}: {w['quality']} (x{w['mult']}, {w['how']})"}
            dmg = s.damaged_share
            dfact = [{"id": f"fact:damage:{s.id}:{year}", "text": f"{round(100 * dmg)}% of fields damaged"}] if dmg else []
            mult = w["mult"] * (1 - dmg)
            s.lord_store_kg -= max(s.lord_store_kg, 0.0) * loss
            lab_now = sum(h.labour(wshare) for h in s.households if h.cls in ("villein", "slave"))
            if s.labour0 is None:
                s.labour0 = lab_now
            lab = min(1.0, lab_now / s.labour0) if s.labour0 else 1.0     # labour services and slaves work the demesne
            if s.demesne_days is not None:            # reported days done replace the head count
                need_days = s.demesne_acres * (1 - fallow) * DAYS_PER_ACRE
                lab = min(1.0, s.demesne_days / need_days) if need_days else 1.0
                s.demesne_days = None
            s.lord_store_kg += round(s.demesne_acres * lab * (1 - fallow) * (yld * mult - seedkg) * (1 - tithe), 1)
            for h in s.households:
                if self.roster is not None and h.cls != "slave":
                    got = self.roster(h.id, year)
                    if got is not None:
                        self.apply({"kind": "crew", "household": h.id, "people": got, "year": year, "source": "roster"})
                mouths = h.mouths()
                eat = mouths * need
                if h.cls == "slave":
                    s.lord_store_kg -= eat
                    eat = 0.0
                h.goods_kg = round(h.goods_kg * (1 - wear), 1)
                carried = max(h.store_kg - eat, 0.0)
                h.store_kg -= eat + carried * loss    # the year since the last harvest, and storage losses
                if h.cls not in ("slave", "lord"):
                    h.store_kg -= cash                # sold for things a household must buy
                if h.cls in ("bordar", "cottar"):
                    paid = min(days * wage, max(s.lord_store_kg, 0.0))
                    s.lord_store_kg -= paid
                    h.store_kg += paid
                hungry = h.store_kg < 0
                if hungry:
                    h.store_kg = 0.0
                arable = h.land_acres * (1 - fallow)
                fc = self.field_capacity(h, s, arable)
                if h.reported is not None:
                    self._undo.append((h, "reported", h.reported))
                    h.reported = None                 # a report covers one year
                if h.team_acres:
                    self._undo.append((h, "team_acres", h.team_acres))
                    h.team_acres = 0.0                # a borrowed team covers one year
                own, own_acres = fc["workers"], fc["own_acres"]
                if h.labour0 is None and h.cls != "slave":
                    # the household as counted (its crew, else its head count, not a work_done report)
                    # at its first harvest sets the help
                    base = self.field_capacity(h, s, arable, head_count=h.crew is None)["own_acres"]
                    h.labour0 = base
                    h.help_acres = round(max(0.0, arable - base) * helpshare, 1)
                    self._undo += [(h, "labour0", None), (h, "help_acres", None)]
                helped = (h.help_acres or 0.0) * (min(1.0, own_acres / h.labour0) if h.labour0 else 0.0)
                can = own_acres + helped if h.cls != "slave" else arable
                sown = min(arable, can)
                gross = sown * yld * mult
                h.store_kg += gross - sown * seedkg - (gross * tithe if h.cls != "slave" else 0.0)
                facts = [wfact, *dfact,
                         {"id": f"fact:holding:{h.id}:{year}", "text": f"{h.id} sows {round(sown, 1)} of {h.land_acres} acres ({h.cls})"},
                         *([{"id": f"fact:capacity:{h.id}:{year}", "text": fc["text"]}] if h.cls != "slave" else []),
                         *([{"id": f"fact:help:{h.id}:{year}",
                             "text": f"kin, neighbours and hired hands work about {round(helped, 1)} acres (inferred)"}] if helped else []),
                         *([{"id": f"fact:labour:{h.id}:{year}", "causes": [c["id"] for c in h.labour_causes],
                             "text": f"only {own:.1f} workers" + (f" and help for {round(helped, 1)} acres" if helped else "")
                                     + f": {round(arable - sown, 1)} acres left unsown"}]
                           if sown < arable - 0.05 else []),
                         {"id": f"fact:mouths:{h.id}:{year}", "text": f"{mouths:g} people need {round(mouths * need)} kg a year"}]
                if hungry:
                    facts.append({"id": f"fact:hungry:{h.id}:{year - 1}", "text": "ran out of food before this harvest"})
                if sown < arable - 0.05:
                    out.append(self._sig("labour_short", h, s, year, arable - sown, facts,
                                         workers=round(own, 2), help_acres=round(helped, 1), unsown_acres=round(arable - sown, 1),
                                         limit=fc["limit"]))
                # render at Michaelmas
                if s.holder and h.cls not in ("slave", "lord"):
                    due = sown * yld * render         # fixed by custom from a normal year, not a share of this one
                    if h.store_kg >= due:
                        h.store_kg -= due
                        s.lord_store_kg += due
                    else:
                        paid = max(0.0, h.store_kg)
                        h.store_kg -= paid
                        s.lord_store_kg += paid
                        h.obligations.append(Obligation(s.holder, "arrears", round(due - paid, 1), year + 1, MICHAELMAS,
                                                        id=f"{h.id}:arrears:{year}",
                                                        causes=[f["id"] for f in facts] + [c for f in facts for c in f.get("causes", [])]))
                        out.append(self._sig("rent_unpaid", h, s, year, due - paid, facts, creditor=s.holder))
                # debts falling due or overdue
                for ob in h.obligations:
                    if ob.kind in ("debt", "arrears") and ob.amount > 0 and ob.due_year is not None and ob.due_year <= year:
                        over = (year - ob.due_year) * 12 + (MICHAELMAS - ob.due_month)
                        out.append(self._sig("debt_due", h, s, year, ob.amount, facts, debtor=h.id, creditor=ob.to,
                                             obligation=ob.id, overdue_months=max(0, over), debt_causes=list(ob.causes)))
                cap = param("store_cap_years", pk) * mouths * need
                sold = max(0.0, h.store_kg - cap) if mouths else 0.0
                if sold:
                    h.goods_kg = round(h.goods_kg + sold, 1)
                    h.store_kg = cap
                months = 12 * h.store_kg / (mouths * need) if mouths else 99.0
                if h.cls == "slave":
                    h.store_kg = round(h.store_kg, 1)
                    continue                         # fed from the lord's store; see lord_short
                if months < 12:
                    sig = self._sig("shortage", h, s, year, mouths * need - h.store_kg, facts,
                                    months_left=round(months, 1), goods_kg=h.goods_kg, livestock=h.livestock)
                    out.append(sig)
                    lab = [c for f in facts for c in f.get("causes", [])]
                    self._undo.append((h, "last_short", h.last_short))
                    h.last_short = {"id": sig["id"], "year": year,
                                    "causes": [f["id"] for f in facts if f["id"].startswith(("fact:labour:", "fact:harvest:",
                                                                                          "fact:damage:", "fact:hungry:"))] + lab}
                if sold:
                    out.append(self._sig("surplus", h, s, year, sold, facts,
                                         months_left=round(months, 1), goods_kg=h.goods_kg))
                h.store_kg = round(h.store_kg, 1)
            s.damaged_share = 0.0
            if s.lord_store_kg < 0:
                out.append({"id": f"sig:lord_short:{s.id}:{year}", "kind": "lord_short", "settlement": s.id,
                            "holder": s.holder, "year": year, "amount": round(-s.lord_store_kg, 1),
                            "causes": [wfact], "status": "generated"})
            keep = param("lord_reserve_years", pk) * (days * wage * sum(h.cls in ("bordar", "cottar") for h in s.households)
                                                      + need * sum(h.mouths() for h in s.households if h.cls == "slave"))
            sent = max(0.0, s.lord_store_kg - keep) if s.holder else 0.0
            s.lord_store_kg -= sent
            out.append({"id": f"sig:lord_income:{s.id}:{year}", "kind": "lord_income", "settlement": s.id,
                        "holder": s.holder, "year": year, "amount": round(sent, 1), "reserve": round(s.lord_store_kg, 1),
                        "causes": [wfact, {"id": f"fact:demesne:{s.id}:{year}", "text": f"demesne {s.demesne_acres} acres"}],
                        "status": "generated"})
        if self.market_book is not None:
            self.market_book.note_harvest(year, out)
        if self.keep_signals:
            self.log.extend(out)
        return out

    @staticmethod
    def _sig(kind, h, s, year, amount, facts, **kw) -> dict:
        return {"id": f"sig:{kind}:{h.id}:{year}" + (f":{kw['obligation']}" if "obligation" in kw else ""),
                "kind": kind, "household": h.id, "settlement": s.id, "year": year, "amount": round(amount, 1),
                "causes": list(facts), "status": "generated", **kw}

    # -- choices made elsewhere -------------------------------------------------
    def apply(self, action: dict) -> dict:
        """kinds: lend {from, to, amount, due_year, due_month?}, repay {household, obligation, amount},
        forgive {household, obligation}, seize_livestock {household, to, head},
        seize_land {household, to (settlement lord), acres}, sell_livestock {household, head}, sell_goods {household, amount?},
        transfer {from, to, amount}, migrate {person, household, worker?=True}, join_retinue {person, household, worker?=True},
        death {person, household, worker?=True} (one fewer mouth and, if a worker, one fewer worker),
        forage {settlement, share | kg, fields_damaged?, cause?},
        sell / buy {household, market, good (grain | oxen), qty, year, month, week, person?}, attend {household, market,
        year, month, week, person}, crew {household, people: [{person, age, health?, skill?, away_months?} | {person, capacity}]}
        (who works the holding; see person_capacity and field_capacity), work_done {household, field_days} or {settlement, demesne_days}, levy_losses {settlement, men, people?: {household: person}}
        (one man per household, free men and villeins first, never the last mouth). `from`/`to` may be a household or a settlement
        (its lord's store). Returns the action with an id and its effect, both under
        "effect" and at the top level (where the name is not an action field)."""
        k = action["kind"]
        eff: dict = {}

        def store(x):
            return (self.household(x), "store_kg") if ":h" in x else (self.settlements[x], "lord_store_kg")

        if k in ("lend", "transfer"):
            (a, fa), (b, fb) = store(action["from"]), store(action["to"])
            amt = float(action["amount"])
            setattr(a, fa, getattr(a, fa) - amt)
            setattr(b, fb, getattr(b, fb) + amt)
            if k == "lend":
                why = list(action.get("causes") or []) + ([action["cause"]] if action.get("cause") else [])
                if ":h" in action["to"]:
                    ls = self.household(action["to"]).last_short
                    if ls and (action.get("year") is None or action["year"] - ls["year"] <= 1):
                        why += [ls["id"], *ls["causes"]]      # borrowed against the latest shortage and what caused it
                ob = Obligation(action["from"], "debt", amt, action.get("due_year"), action.get("due_month", MICHAELMAS),
                                id=f"{action['to']}:debt:{self._seq}", note=action.get("note", ""),
                                causes=list(dict.fromkeys(why)))
                eff["causes"] = ob.causes
                b.obligations.append(ob)
                eff["obligation"] = ob.id
        elif k in ("repay", "forgive"):
            h = self.household(action["household"])
            ob = next(o for o in h.obligations if o.id == action["obligation"])
            amt = ob.amount if k == "forgive" else min(float(action.get("amount", ob.amount)), ob.amount, max(h.store_kg, 0))
            if k == "repay":
                h.store_kg -= amt
                c, fc = store(ob.to) if ob.to != "church" else (None, None)
                if c is not None:
                    setattr(c, fc, getattr(c, fc) + amt)
            ob.amount = round(ob.amount - amt, 1)
            eff["remaining"] = ob.amount
        elif k == "seize_livestock":
            h = self.household(action["household"])
            head = min(float(action["head"]), h.livestock)
            h.livestock -= head
            if ":h" in action.get("to", ""):
                self.household(action["to"]).livestock += head
            eff["head"] = head
        elif k == "seize_land":
            h = self.household(action["household"])
            acres = min(float(action["acres"]), h.land_acres)
            h.land_acres -= acres
            if ":h" in action.get("to", ""):
                self.household(action["to"]).land_acres += acres
            else:
                self.settlements[h.settlement].demesne_acres += acres
            eff["acres"] = acres
        elif k == "sell_livestock":
            h = self.household(action["household"])
            head = min(float(action["head"]), h.livestock)
            h.livestock -= head
            h.store_kg += head * param("ox_price_kg_grain", self.pick)
            eff["grain_kg"] = head * param("ox_price_kg_grain", self.pick)
        elif k in ("sell", "buy", "attend"):
            if self.market_book is None:
                raise ValueError("no markets loaded (add_markets)")
            eff = (self.market_book.attend if k == "attend" else self.market_book.trade)(action)
        elif k == "crew":
            # who works the holding: [{person, age, health?, skill?, away_months?}] or {person, capacity}
            h = self.household(action["household"])
            self._undo.append((h, "crew", h.crew))
            before = h.labour(param("worker_share", self.pick), HARVEST_MONTHS)
            crew = []
            for c in action.get("people", []):
                cap = c["capacity"] if "capacity" in c else person_capacity(c.get("age"), c.get("health", 1.0), c.get("skill", 0.0))
                crew.append({"person": c.get("person"), "capacity": float(cap), "away_months": list(c.get("away_months") or [])})
            h.crew = crew
            eff["workers"] = round(h.labour(0.0), 2)
            after = h.labour(0.0, HARVEST_MONTHS)
            eff["fewer_hands"] = after < before - 1e-6 or any(c["away_months"] for c in crew)
        elif k == "plough_share":
            # a household with oxen to spare ploughs another's strips with its team (co-aration); the borrower
            # owes for it however the village records (labour, food); counts for this year's harvest only
            h = self.household(action["household"])
            acres = max(0.0, float(action["acres"]))
            self._undo.append((h, "team_acres", h.team_acres))
            h.team_acres = round(h.team_acres + acres, 2)
            eff["acres"] = acres
            eff["from"] = action.get("from")
        elif k == "work_done":
            # days of field work actually done this year (People & Journeys' weekly work)
            if "household" in action:
                h = self.household(action["household"])
                self._undo.append((h, "reported", h.reported))
                h.reported = float(action["field_days"]) / (param("acres_per_worker", self.pick) * DAYS_PER_ACRE)
                eff["workers"] = round(h.reported, 2)
            else:
                s = self.settlements[action["settlement"]]
                self._undo.append((s, "demesne_days", s.demesne_days))
                s.demesne_days = float(action["demesne_days"])
                eff["demesne_days"] = s.demesne_days
        elif k == "sell_goods":
            h = self.household(action["household"])
            amt = min(float(action.get("amount", h.goods_kg)), h.goods_kg)
            got = amt * param("resale_share", self.pick)
            h.goods_kg -= amt
            h.store_kg += got
            eff["grain_kg"] = round(got, 1)
        elif k in ("migrate", "join_retinue", "death"):
            h = self.household(action["household"])
            if h.crew is not None:
                self._drop_crew(h, action.get("person"))
            elif action.get("worker", True):
                h.workers = self._less_one(h)
            if action.get("person") in h.people:
                h.people.remove(action["person"])
                h.members = float(len(h.people))
            elif not h.people:
                h.members = max(0.0, h.members - 1)
            if k == "migrate":
                eff["debts"] = [{"obligation": o.id, "amount": o.amount, "causes": list(o.causes)}
                                for o in h.obligations if o.kind in ("debt", "arrears") and o.amount > 0]
            if k == "migrate" and h.mouths() == 0:
                s = self.settlements[h.settlement]
                s.demesne_acres += h.land_acres
                s.households.remove(h)
                eff["household_left"] = h.id
        elif k == "levy_losses":
            s = self.settlements[action["settlement"]]
            men = float(action.get("men", 0))
            left = men
            order = ["free", "villein", "bordar", "cottar", "smith", "priest"]
            hs = sorted((h for h in s.households if h.cls in order), key=lambda h: (order.index(h.cls), h.id))
            dead, rounds = [], 0                 # spread one man per household, round by round
            touched = []
            while left > 0 and hs and rounds < 3:
                for h in hs:
                    if left <= 0:
                        break
                    if h.mouths() < 2:
                        continue
                    self._undo.append((h, "members", h.members))
                    self._undo.append((h, "people", list(h.people)))
                    self._undo.append((h, "workers", h.workers))
                    self._undo.append((h, "crew", None if h.crew is None else list(h.crew)))
                    person = action.get("people", {}).get(h.id)
                    touched.append((h, person))
                    if h.crew is not None:
                        self._drop_crew(h, person)
                    else:
                        h.workers = self._less_one(h)     # the men taken are workers
                    if h.people:
                        if person in h.people:
                            h.people.remove(person)
                            dead.append(person)
                        h.members = float(len(h.people))
                    else:
                        h.members = max(0.0, h.members - 1)
                    left -= 1
                rounds += 1
            eff["men_removed"] = round(men - left, 1)
            eff["not_removed"] = round(max(left, 0), 1)
            eff["people"] = dead
        elif k == "forage":
            s = self.settlements[action["settlement"]]
            share = float(action.get("share", 0.0))
            if "kg" in action:                   # an amount instead of a share: taken evenly from every store
                held = sum(max(h.store_kg, 0) for h in s.households) + max(s.lord_store_kg, 0)
                share = min(1.0, float(action["kg"]) / held) if held > 0 else 0.0
                eff["asked_kg"] = float(action["kg"])
            taken = 0.0
            self._undo += [(h, "store_kg", h.store_kg) for h in s.households]
            self._undo += [(s, "lord_store_kg", s.lord_store_kg), (s, "damaged_share", s.damaged_share)]
            for h in s.households:
                t = max(h.store_kg, 0) * share
                h.store_kg -= t
                taken += t
            taken += max(s.lord_store_kg, 0) * share
            s.lord_store_kg -= max(s.lord_store_kg, 0) * share
            s.damaged_share = min(1.0, s.damaged_share + float(action.get("fields_damaged", 0.0)))
            eff["taken_kg"] = round(taken, 1)
        else:
            raise ValueError(f"unknown action {k}")
        rec = {"id": f"act:{k}:{self._seq}", **action, **{x: v for x, v in eff.items() if x not in action}, "effect": eff}
        self._seq += 1
        # remember what took a household's hands or oxen, so labour_short can cite it
        hit = []
        if k in ("migrate", "join_retinue", "death", "crew", "work_done", "seize_livestock", "sell_livestock") \
                and "household" in action and "household_left" not in eff:
            hit = [(self.household(action["household"]), action.get("person"))]
        elif k == "levy_losses":
            hit = touched
        by_hh = action.get("causes") if isinstance(action.get("causes"), dict) else {}
        if k in ("crew", "work_done") and not eff.get("fewer_hands") and not (action.get("cause") or by_hh or any(
                isinstance(c, dict) and c.get("cause") for c in action.get("people", []))):
            hit = []                  # a routine report that takes no hands away cites nothing
        for h, person in hit:
            cause = by_hh.get(h.id) or action.get("cause") or rec["id"]
            new = [{"id": cause, "act": rec["id"], "text": k + (f" of {person}" if person else "") + f" ({rec['id']})"}]
            if k == "crew":           # per-person causes on a crew are cited too
                new += [{"id": c["cause"], "act": rec["id"], "text": f"crew: {c.get('person')} ({rec['id']})"}
                        for c in action.get("people", []) if isinstance(c, dict) and c.get("cause") and c["cause"] != cause]
            self._undo.append((h, "labour_causes", list(h.labour_causes)))
            h.labour_causes = (h.labour_causes + new)[-6:]
        self.log.append({"kind": "action", **rec})
        return rec

    # -- travel between settlements ----------------------------------------------
    def travel(self, a: str, b: str, traveller: str, year: int, month: int, **kw) -> dict | None:
        if self.graph is None:
            return None
        na, nb = self.settlements[a].node, self.settlements[b].node
        if na == nb:
            return {"from": na, "to": nb, "days": 0.0, "days_low": 0.0, "days_high": 0.0, "km": 0.0, "path": [],
                    "modes": [], "causes": ["same transport node"], "status": "inferred"}
        return self.graph.travel(na, nb, traveller, year, month, **kw)

    # -- markets ----------------------------------------------------------------
    def add_markets(self, markets: list):
        from .markets import MarketBook
        self.market_book = MarketBook(self, markets)
        return self.market_book

    def markets_open(self, settlement: str, year: int, month: int, week: int) -> list:
        return self.market_book.open(settlement, year, month, week) if self.market_book else []

    def market_price(self, market: str, good: str, year: int, month: int) -> dict:
        return self.market_book.price(market, good, year, month)

    def market_log(self, market: str, year: int, month: int, week: int) -> list:
        return self.market_book.who_came(market, year, month, week) if self.market_book else []

    def field_capacity(self, h: Household, s: Settlement, arable: float, head_count: bool = False) -> dict:
        """Sown acres the household can manage on its own this year (model).
        A work_done report for the year wins over the crew and the head count
        (the days are taken as worked on its own land, so no week-work is
        taken off and no season split is applied); the oxen cap still applies.
        Otherwise labour is the smaller of ploughing-season and harvest-season workers
        (a crew member away in either counts less), less a villein's week-work
        on the demesne (the same days are not counted twice), with diminishing
        returns. Ploughing needs oxen: a household's share of a team of eight
        ploughs its share of a ploughland; without oxen only spade work."""
        pk = self.pick
        wshare = param("worker_share", pk)
        reported = False
        if head_count:
            w_pl = w_hv = h.mouths() * wshare
        elif h.reported is not None:          # days actually worked on its own land: season, absences and health are in them
            w_pl = w_hv = h.reported
            reported = True
        else:
            w_pl, w_hv = h.labour(wshare, PLOUGH_MONTHS), h.labour(wshare, HARVEST_MONTHS)
        w = min(w_pl, w_hv)
        ww = param("week_work_days", pk) / 6 if (h.cls == "villein" and s.holder and not reported) else 0.0
        net = max(0.0, w - ww)
        lab_acres = param("acres_per_worker", pk) * net ** param("labour_returns", pk) if net else 0.0
        fallow = param("fallow_share", pk)
        plough = (h.livestock / TEAM_OXEN) * param("acres_per_ploughland", pk) * (1 - fallow) + param("hand_acres", pk) * net \
            + h.team_acres
        own = min(lab_acres, plough)
        limit = "labour" if lab_acres <= plough else "oxen"
        txt = ((f"{w:.2f} workers from the field days reported" if reported else
                f"{w:.2f} workers (ploughing {w_pl:.2f}, harvest {w_hv:.2f})")
               + (f", {ww:.2f} of them on the lord's demesne" if ww else "")
               + f": labour for {lab_acres:.1f} acres, {h.livestock:g} oxen for {plough:.1f}; {limit} limits it")
        return {"workers": round(w, 3), "reported": reported, "net_workers": round(net, 3), "labour_acres": round(lab_acres, 1),
                "plough_acres": round(plough, 1), "own_acres": round(own, 1), "limit": limit, "text": txt,
                "arable": round(arable, 1)}

    @staticmethod
    def _drop_crew(h: Household, person):
        """Take a person out of the crew: the named one, else the strongest worker."""
        if not h.crew:
            return
        i = next((j for j, c in enumerate(h.crew) if person and c.get("person") == person), None)
        if i is None:
            i = max(range(len(h.crew)), key=lambda j: h.crew[j].get("capacity", 0))
        h.crew = h.crew[:i] + h.crew[i + 1:]

    def _less_one(self, h: Household) -> float:
        """Workers left after one goes. A small household whose counted workers
        are below one keeps the remaining people's share (one of two leaves
        half, not nothing)."""
        lab, n = h.labour(param("worker_share", self.pick)), h.mouths()
        if lab > 1:
            return lab - 1
        return lab * (n - 1) / n if n > 1 else 0.0

    def mark(self):
        """Start recording levy losses so restore() can undo them (one
        simulation run after another on the same loaded economy)."""
        self._undo = []
        self._mark_log = len(self.log)

    def restore(self):
        """Undo levy losses and foraging since mark() and drop the actions logged since then."""
        for obj, attr, old in reversed(self._undo):
            setattr(obj, attr, old)
        self._undo = []
        if getattr(self, "_mark_log", None) is not None:
            del self.log[self._mark_log:]

    @staticmethod
    def _value(s: Settlement, year: int) -> dict:
        """Domesday annual value for `year`: TRE (1066) before 1086 where given,
        else 1086 (labelled), with every recorded value alongside."""
        v = (s.recorded or {}).get("annual_value_pence") or {}
        order = ("1066", "later", "1086") if year < 1086 else ("1086", "later", "1066")
        when = next((w for w in order if v.get(w) is not None), None)
        return {"annual_value_pence": v.get(when) if when else None, "annual_value_when": when,
                "annual_value_by_year": dict(v)}

    def settlements_in(self, polity: str, year: int) -> list[dict]:
        """Settlements whose transport node lies in `polity` in `year` (via
        Graph.realm), with holder and household summary, for recruitment."""
        out = []
        realm: dict = {}
        for s in self.settlements.values():
            if self.graph is None or s.node is None:
                continue
            if s.node not in realm:
                realm[s.node] = self.graph.realm(s.node, year)
            if polity not in realm[s.node]:
                continue
            out.append({"id": s.id, "name": s.name, "node": s.node, "lon": s.lon, "lat": s.lat,
                        "holder": s.holder, "status": s.status,
                        "households": len(s.households), "people": round(sum(h.mouths() for h in s.households), 1),
                        "by_class": dict(__import__("collections").Counter(h.cls for h in s.households)),
                        "store_kg": round(sum(h.store_kg for h in s.households), 1),
                        "goods_kg": round(sum(h.goods_kg for h in s.households), 1),
                        "oxen": round(sum(h.livestock for h in s.households), 1),
                        "lord_store_kg": round(s.lord_store_kg, 1),
                        **self._value(s, year)})
        return out

    def state(self) -> dict:
        return {sid: asdict(s) for sid, s in self.settlements.items()}
