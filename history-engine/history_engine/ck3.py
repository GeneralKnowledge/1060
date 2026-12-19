"""Read a local copy of Crusader Kings III history files (or a mod laid out the
same way) into plain dictionaries.

These files belong to Paradox Interactive or to mod authors. This module reads
a folder the user already has; it downloads nothing, and nothing it reads is
committed to this repository. In the knowledge base everything from here is
marked as game-derived (`independent = False`).
"""

from __future__ import annotations

import os

from . import pdx

TIERS = {"e": "empire", "k": "kingdom", "d": "duchy", "c": "county", "b": "barony"}


def _read(path: str) -> str:
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        return f.read()


def _files(folder: str) -> list[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".txt"))


def _is_title(k) -> bool:
    return isinstance(k, str) and len(k) > 2 and k[1] == "_" and k[0] in TIERS


def title_tree(game: str, roots: tuple) -> dict[str, str | None]:
    """title -> de jure parent, for every title at or below `roots` (baronies skipped)."""
    out: dict[str, str | None] = {}

    def walk(block, parent, inside):
        for k, _, v in block:
            if _is_title(k) and isinstance(v, list):
                here = inside or k in roots
                if here and k[0] != "b":
                    out[k] = parent if inside else None
                walk(v, k, here)

    for path in _files(os.path.join(game, "common", "landed_titles")):
        walk(pdx.parse(_read(path)), None, False)
    return out


def title_history(game: str, titles: set) -> dict[str, list]:
    """title -> [(date, {holder, liege, laws})] in date order."""
    out: dict[str, list] = {}
    for path in _files(os.path.join(game, "history", "titles")):
        for k, _, v in pdx.parse(_read(path)):
            if k in titles and isinstance(v, list):
                rows = out.setdefault(k, [])
                for dk, _, dv in v:
                    d = pdx.date(dk)
                    if not d or not isinstance(dv, list):
                        continue
                    row = {}
                    h, lg = pdx.get(dv, "holder"), pdx.get(dv, "liege")
                    if isinstance(h, str):
                        row["holder"] = h
                    if isinstance(lg, str):
                        row["liege"] = lg.replace("title:", "")
                    laws = pdx.get(dv, "succession_laws")
                    if isinstance(laws, list):
                        row["laws"] = [x[2] for x in laws if isinstance(x[2], str)]
                    if row:
                        rows.append((d, row))
    for rows in out.values():
        rows.sort(key=lambda r: r[0])
    return out


def _find_keys(block, keys, out):
    for k, _, v in block:
        if k in keys and isinstance(v, str):
            out.append((k, v))
        if isinstance(v, list):
            _find_keys(v, keys, out)


def characters(game: str) -> dict[str, dict]:
    """id -> {name, dynasty, father, mother, birth, death, spouses, claims, killer, file}."""
    out: dict[str, dict] = {}
    for path in _files(os.path.join(game, "history", "characters")):
        for cid, _, v in pdx.parse(_read(path)):
            if not isinstance(cid, str) or not isinstance(v, list):
                continue
            c = {"name": pdx.get(v, "name"), "dynasty": pdx.get(v, "dynasty") or pdx.get(v, "dynasty_house"),
                 "father": pdx.get(v, "father"), "mother": pdx.get(v, "mother"), "birth": None, "death": None,
                 "spouses": [], "claims": [], "killer": None, "female": pdx.get(v, "female") == "yes",
                 "file": os.path.basename(path)}
            for dk, _, dv in v:
                d = pdx.date(dk)
                if not d or not isinstance(dv, list):
                    continue
                for k, _, x in dv:
                    if k == "birth":
                        c["birth"] = pdx.date(x) or d
                    elif k == "death":
                        c["death"] = pdx.date(x) or d
                        if isinstance(x, list):
                            c["killer"] = pdx.get(x, "killer")
                    elif k in ("add_spouse", "add_matrilineal_spouse") and isinstance(x, str):
                        c["spouses"].append((d, x))
                found: list = []
                _find_keys(dv, ("add_pressed_claim", "add_unpressed_claim"), found)
                c["claims"] += [(d, t.replace("title:", ""), k == "add_pressed_claim") for k, t in found]
            out[cid] = c
    return out


def holder_spans(rows: list, last_year: int) -> list[tuple]:
    """[(from date, to date, holder id)] from a title's dated rows; holder 0 = vacant."""
    changes = [(d, r["holder"]) for d, r in rows if "holder" in r]
    out = []
    for i, (d, h) in enumerate(changes):
        end = changes[i + 1][0] if i + 1 < len(changes) else (last_year, 12, 31)
        if h != "0" and end > d:
            out.append((d, end, h))
    return out


def liege_at(title: str, year: int, hist: dict, tree: dict) -> str | None:
    """The title this one answers to in `year`: the dated liege if the files
    give one, otherwise its de jure parent. None = independent."""
    best = None
    for d, r in hist.get(title, []):
        if "liege" in r and d[0] <= year:
            best = r["liege"]
    if best is None:
        return tree.get(title)
    return None if best == "0" else best


def top_liege(title: str, year: int, hist: dict, tree: dict) -> str:
    seen = {title}
    while True:
        up = liege_at(title, year, hist, tree)
        if up is None or up in seen:
            return title
        seen.add(up)
        title = up
