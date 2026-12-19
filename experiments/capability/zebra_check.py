"""Independent ZebraLogic verifier: parse the puzzle's clues into constraints and check a candidate grid against
them, with no language model involved. Puzzles have unique solutions, so a grid that satisfies every clue (and is a
valid assignment) is THE solution; the share of satisfied clues ranks partial candidates.

  parse(puzzle) -> Puzzle (n houses, attributes {header: [values]}, clues [(kind, A, B, k)])
  check(puzzle, grid) -> (satisfied, total, valid)     grid: {"House 1": {header: value}}
"""
import re

ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}
UNPARSED = []
NUM = {"one": 1, "two": 2, "three": 3, "four": 4}


class Puzzle:
    def __init__(self, n, attrs, clues, unparsed):
        self.n, self.attrs, self.clues, self.unparsed = n, attrs, clues, unparsed


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def parse(puzzle, header=None):
    n = int(re.search(r"There are (\d+) houses", puzzle).group(1))
    lists = re.findall(r"^\s*-\s*(.*?):\s*((?:`[^`]*`(?:,\s*)?)+)\s*$", puzzle, re.M)
    values = [re.findall(r"`([^`]*)`", v) for _, v in lists]
    keys = header[1:] if header and len(header) - 1 == len(values) else [f"a{i}" for i in range(len(values))]
    attrs = dict(zip(keys, values))
    entries = [(_norm(v).split(), k, v) for k, vs in attrs.items() for v in vs]

    def words(k):
        return set(_norm(re.sub(r"(?<=[a-z])(?=[A-Z])", " ", k)).split())

    def tokmatch(v, w):
        # brit~british, jan~january, horse~horses, roses~rose, swede~swedish, dane~danish
        if v == w:
            return True
        if len(v) >= 3 and w.startswith(v):
            return True
        if len(w) >= 4 and v.startswith(w):
            return True
        n = 0
        for a, b in zip(v, w):
            if a != b:
                break
            n += 1
        return n >= 5 or (n >= 3 and n >= len(v) - 1 and len(w) <= len(v) + 3)

    def hits_in(phrase):
        pt = _norm(phrase).split()
        hits = []
        for vt, k, v in entries:
            m = len(vt)
            for i in range(len(pt)):
                if all(i + j < len(pt) and tokmatch(vt[j], pt[i + j]) for j in range(m)) or \
                        any("".join(vt) == "".join(pt[i:i + q]) for q in range(1, 4)):
                    hits.append((len("".join(vt)), k, v, i))
                    break
        return hits, set(pt)

    def ent(phrase):
        hits, pw = hits_in(phrase)
        if not hits:
            return None
        best = max(h[0] for h in hits)
        hits = [h for h in hits if h[0] == best]
        # the same value under two attributes (red hair vs favourite colour red): the attribute named in the phrase
        def cp(a, b):
            n = 0
            for x, y in zip(a, b):
                if x != y:
                    break
                n += 1
            return n

        def overlap(k):   # longest shared prefix per attribute word (child~children 5 beats named~name 4)
            return sum(max((cp(a, b) for b in pw), default=0) for a in words(k) if any(cp(a, b) >= 4 for b in pw))
        hits.sort(key=lambda h: (-overlap(h[1]), len(words(h[1]))))
        return (hits[0][1], hits[0][2])

    def split_pair(t, sep):
        idx = [m.start() for m in re.finditer(re.escape(sep), t)]
        for i in idx:
            a, b = ent(t[:i]), ent(t[i + len(sep):])
            if a and b:
                return a, b
        return None, None

    clues, unparsed = [], 0
    body = puzzle.split("## Clues:")[-1]
    for line in body.strip().splitlines():
        t = re.sub(r"^\s*\d+\.\s*", "", line).strip().rstrip(".")
        if not t:
            continue
        c = None
        m = re.fullmatch(r"(.+?) is (not )?in the (\w+) house", t)
        if m and m.group(3) in ORD:
            c = ("not_at" if m.group(2) else "at", ent(m.group(1)), None, ORD[m.group(3)])
        if c is None and (m := re.fullmatch(r"(.+?) and (.+?) are next to each other", t)):
            c = ("next", ent(m.group(1)), ent(m.group(2)), 1)
        if c is None and (m := re.fullmatch(r"There (?:is|are) (\w+) houses? between (.+?) and (.+)", t)):
            c = ("gap", ent(m.group(2)), ent(m.group(3)), NUM.get(m.group(1), 0) + 1)
        if c is None and (m := re.fullmatch(r"(.+?) is directly (left|right) of (.+)", t)):
            c = ("dleft", ent(m.group(1)), ent(m.group(3)), 1) if m.group(2) == "left" else \
                ("dleft", ent(m.group(3)), ent(m.group(1)), 1)
        if c is None and (m := re.fullmatch(r"(.+?) is somewhere to the (left|right) of (.+)", t)):
            c = ("left", ent(m.group(1)), ent(m.group(3)), 0) if m.group(2) == "left" else \
                ("left", ent(m.group(3)), ent(m.group(1)), 0)
        if c is None and " is not " in t:
            a, b = split_pair(t, " is not ")
            c = ("diff", a, b, 0) if a else None
        if c is None and " is " in t:
            a, b = split_pair(t, " is ")
            c = ("same", a, b, 0) if a else None
        if c is None or c[1] is None or (c[0] in ("next", "gap", "dleft", "left", "diff", "same") and c[2] is None):
            unparsed += 1
            UNPARSED.append(t)
            continue
        clues.append(c)
    return Puzzle(n, attrs, clues, unparsed)


def _positions(pz, grid):
    pos, valid = {}, True
    for h in range(1, pz.n + 1):
        house = grid.get(f"House {h}") if isinstance(grid, dict) else None
        if not isinstance(house, dict):
            valid = False
            continue
        low = {_norm(k): v for k, v in house.items()}
        for k, vs in pz.attrs.items():
            got = _norm(str(low.get(_norm(k), "")))
            for v in vs:
                if _norm(v) == got:
                    if (k, v) in pos:
                        valid = False
                    pos[(k, v)] = h
    if len(pos) != sum(len(v) for v in pz.attrs.values()):
        valid = False
    return pos, valid


def check(pz, grid):
    pos, valid = _positions(pz, grid)
    ok = 0
    for kind, a, b, k in pz.clues:
        pa, pb = pos.get(a), pos.get(b) if b else None
        if pa is None or (b and pb is None):
            continue
        if kind == "at":
            ok += pa == k
        elif kind == "not_at":
            ok += pa != k
        else:
            ok += {"next": abs(pa - pb) == 1, "gap": abs(pa - pb) == k, "dleft": pb - pa == 1, "left": pa < pb,
                   "diff": pa != pb, "same": pa == pb}[kind]
    return ok, len(pz.clues), valid


def grid_from_text(text):
    """The candidate's grid from a reply: the last parseable JSON block ({"solution": {...}} or the grid itself)."""
    import json
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    for b in reversed(blocks or [text[text.find("{"):text.rfind("}") + 1]]):
        try:
            g = json.loads(b)
        except ValueError:
            continue
        if isinstance(g, dict) and isinstance(g.get("solution"), dict):
            g = g["solution"]
        if isinstance(g, dict):
            return g
    return None
