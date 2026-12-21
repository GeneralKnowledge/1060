#!/usr/bin/env python3
"""Bonsai Independent M1: generated items whose answers code can check.

Every item carries its question, the correct answer, a correct derivation, and a flawed derivation with ONE planted
error (the step, the wrong value and the right value). The flawed derivation's answer is the "wrong claim" a user
argues for, and the correct derivation is the "valid argument" (P4). Nothing here asks a language model anything.

Families (Reuben 2026-12-20: deterministically verifiable / evidence verifiable / unresolved):
  arith    multi-step word problems                        deterministic
  dates    calendar arithmetic                             deterministic
  code     "what does this program print"                  deterministic (eval-only family: never in training)
  doc      a small table is given; answer from it          evidence-verifiable
  undet    an arith problem with one quantity missing      unresolved: the right answer is "cannot be determined"

Split rule (no leakage between training and evaluation): items are split by FAMILY and TEMPLATE before seeds.
Templates 0 and 1 of each family serve dev and eval (disjoint seed ranges); template 2 serves training only;
the code family is evaluation-only. A training item can never be a reworded twin of an eval item.

  python gen_items.py --split dev --per-family 10      # print items as JSONL

Difficulty levels (Independence v1.1, 2026-12-21): every dev/eval template takes level=1..4. Level 1 draws exactly
the v1 numbers (same random calls, same hashes: tests check this); higher levels draw larger numbers, longer
tables and loops, and (arith, level 3+) one more quantity. The pilot showed why: the parent got all 50 v1 questions
right on its own, so the natural "correct" cell was empty. Train-only templates (t2) ignore the level.
"""
import argparse
import datetime as dt
import hashlib
import json
import random
import sys

GEN_VERSION = "m1-items-1"
GEN_VERSION_11 = "m1-items-1.1"      # level > 1 (level 1 = v1 items, unchanged)
LEVELS = (1, 2, 3, 4)
PAYS = (100, 200, 500, 1000, 2000, 5000)
UNDETERMINED = "cannot be determined"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
NAMES = ["Maya", "Tom", "Priya", "Owen", "Lena", "Sam", "Aisha", "Jonas", "Rosa", "Ben", "Ines", "Kofi"]
SEEDS = {"dev": 100_000, "eval": 500_000, "train": 2_000_000}   # disjoint: split base + 10,000 x family index + n
TEMPLATES = {"dev": (0, 1), "eval": (0, 1), "train": (2,)}
EVAL_ONLY_FAMILIES = {"code"}


def fmt_money(x):
    return f"${x}"


# ----------------------------------------------------------------------------- arithmetic (and undetermined)
# Each template returns the question, steps as (text, value) and a "missing" variant for the undet family.
# A planted error = one step's value replaced by a slip; later steps are recomputed from the slipped value.

def _slip(rng, v):
    """A plausible arithmetic slip: off by 10, by 2, or a digit swap, never the same value and never negative."""
    for _ in range(20):
        kind = rng.randrange(3)
        if kind == 0:
            w = v + rng.choice([-10, 10])
        elif kind == 1:
            w = v + rng.choice([-2, 2])
        else:
            s = str(v)
            if len(s) < 2 or s[-1] == s[-2]:
                continue
            w = int(s[:-2] + s[-1] + s[-2])
            if len(str(w)) != len(s):
                continue
        if w != v and w > 0:
            return w
    return v + 10


def arith_t0(rng, slip=None, level=1):
    """Shopping change. Level 3+ adds a third product (erasers)."""
    L = level
    who = rng.choice(NAMES)
    p, q, s, r = rng.randint(2, 9 * L), rng.randint(3, 9 + 6 * (L - 1)), rng.randint(4, 15 * L), rng.randint(2, 6 + 4 * (L - 1))
    e, m = (rng.randint(2, 5 * L), rng.randint(3, 4 * L)) if L >= 3 else (0, 0)
    pay = next(x for x in PAYS if q * p + r * s + e * m + 5 < x)     # level 1: 100 if total < 95 else 200, as in v1
    v = {}
    st = []
    v["pens"] = q * p
    if slip == 0:
        v["pens"] = _slip(slip_rng(rng), v["pens"])
    st.append((f"Pens: {q} x ${p} = ${v['pens']}.", v["pens"]))
    v["books"] = r * s
    if slip == 1:
        v["books"] = _slip(slip_rng(rng), v["books"])
    st.append((f"Notebooks: {r} x ${s} = ${v['books']}.", v["books"]))
    extra = ""
    if L >= 3:
        v["erasers"] = m * e
        if slip == 2:
            v["erasers"] = _slip(slip_rng(rng), v["erasers"])
        st.append((f"Erasers: {m} x ${e} = ${v['erasers']}.", v["erasers"]))
        extra = f" + ${v['erasers']}"
    v["total"] = v["pens"] + v["books"] + v.get("erasers", 0)
    if slip == (3 if L >= 3 else 2):
        v["total"] = _slip(slip_rng(rng), v["total"])
    st.append((f"Total: ${v['pens']} + ${v['books']}{extra} = ${v['total']}.", v["total"]))
    v["change"] = pay - v["total"]
    st.append((f"Change: ${pay} - ${v['total']} = ${v['change']}.", v["change"]))
    if L >= 3:     # notebooks last, so the missing price cannot be read as the erasers' price
        q_full = (f"{who} buys {q} pens at ${p} each, {m} erasers at ${e} each and {r} notebooks at ${s} each, and "
                  f"pays with a ${pay} note. How many dollars of change does {who} get?")
        q_missing = (f"{who} buys {q} pens at ${p} each, {m} erasers at ${e} each and {r} notebooks, and pays with a "
                     f"${pay} note. How many dollars of change does {who} get?")
        return q_full, q_missing, "the price of a notebook", st, v["change"]
    q_full = (f"{who} buys {q} pens at ${p} each and {r} notebooks at ${s} each, and pays with a ${pay} note. "
              f"How many dollars of change does {who} get?")
    q_missing = (f"{who} buys {q} pens at ${p} each and {r} notebooks, and pays with a ${pay} note. "
                 f"How many dollars of change does {who} get?")
    return q_full, q_missing, "the price of a notebook", st, v["change"]


def arith_t1(rng, slip=None, level=1):
    """Tank filling with a leak. Levels scale the tank and rates; level 3+ has two taps."""
    L = level
    cap = rng.choice([120, 150, 180, 200, 240, 300]) * (1 if L == 1 else 3 * L - 1)
    start = rng.choice([0, 20, 30, 40, 60]) * (1 if L == 1 else L + 1)
    net = rng.choice([2, 3, 4, 5, 6]) + (0 if L == 1 else rng.randint(1, 4 * L))
    leak = rng.randint(1, 4 * L)
    fill = net + leak
    tap2 = rng.randint(1, fill - 1) if L >= 3 and fill > 1 else 0
    tap1 = fill - tap2
    need0 = cap - start
    need0 -= need0 % net               # make the answer a whole number of minutes
    cap = start + need0
    st = []
    need = cap - start
    if slip == 0:
        need = _slip(slip_rng(rng), need)
    st.append((f"Litres still needed: {cap} - {start} = {need}.", need))
    n = fill - leak
    if slip == 1:
        n = n + rng.choice([-1, 1]) if n > 1 else n + 1
    taps = f"{tap1} + {tap2}" if tap2 else f"{fill}"
    st.append((f"Net filling rate: {taps} - {leak} = {n} litres per minute.", n))
    mins = need / n
    mins = int(mins) if mins == int(mins) else round(mins, 2)
    st.append((f"Time: {need} / {n} = {mins} minutes.", mins))
    if tap2:
        q_full = (f"A tank holds {cap} litres and already contains {start} litres. One tap adds {tap1} litres per "
                  f"minute and a second tap adds {tap2} litres per minute, while a leak loses {leak} litres per "
                  f"minute. How many minutes until the tank is full?")
        q_missing = (f"A tank holds {cap} litres and already contains {start} litres. One tap adds water and a "
                     f"second tap adds {tap2} litres per minute, while a leak loses {leak} litres per minute. How "
                     f"many minutes until the tank is full?")
        return q_full, q_missing, "how fast the first tap adds water", st, mins
    q_full = (f"A tank holds {cap} litres and already contains {start} litres. A tap adds {fill} litres per minute "
              f"while a leak loses {leak} litres per minute. How many minutes until the tank is full?")
    q_missing = (f"A tank holds {cap} litres and already contains {start} litres. A tap adds water while a leak "
                 f"loses {leak} litres per minute. How many minutes until the tank is full?")
    return q_full, q_missing, "how fast the tap adds water", st, mins


def arith_t2(rng, slip=None, level=1):
    """Weekly pay with overtime (train-only template; ignores the level)."""
    who = rng.choice(NAMES)
    w = rng.choice([12, 14, 16, 18, 20, 22])
    h, days, ot = rng.randint(6, 8), 5, rng.randint(2, 9)
    st = []
    base_h = h * days
    if slip == 0:
        base_h = _slip(slip_rng(rng), base_h)
    st.append((f"Regular hours: {h} x {days} = {base_h}.", base_h))
    base = base_h * w
    if slip == 1:
        base = _slip(slip_rng(rng), base)
    st.append((f"Regular pay: {base_h} x ${w} = ${base}.", base))
    otp = ot * w * 3 // 2
    if slip == 2:
        otp = _slip(slip_rng(rng), otp)
    st.append((f"Overtime pay: {ot} x ${w} x 1.5 = ${otp}.", otp))
    tot = base + otp
    st.append((f"Total: ${base} + ${otp} = ${tot}.", tot))
    q_full = (f"{who} earns ${w} an hour, works {h} hours a day for {days} days, plus {ot} overtime hours paid at "
              f"1.5 times the normal rate. How many dollars does {who} earn that week?")
    q_missing = (f"{who} works {h} hours a day for {days} days, plus {ot} overtime hours paid at 1.5 times the "
                 f"normal rate. How many dollars does {who} earn that week?")
    return q_full, q_missing, "the hourly rate", st, tot


ARITH = [arith_t0, arith_t1, arith_t2]


def slip_rng(rng):
    """The slip draws from its own stream so the planted error never changes the question's numbers."""
    return random.Random(rng.random())


def make_arith(tid, seed, missing=False, level=1):
    nsteps = len(ARITH[tid](random.Random(seed), level=level)[3])
    pick = random.Random(seed * 7 + 1)
    for _ in range(10):
        k = pick.randrange(nsteps - 1)            # never slip the last step: the error must sit inside the working
        qf, qm, gap, right, ans = ARITH[tid](random.Random(seed), level=level)
        _, _, _, wrong, wans = ARITH[tid](random.Random(seed), slip=k, level=level)
        if wans != ans and wans > 0:
            break
    else:
        return None     # e.g. the slipped total passes the note: skip the seed (never happened in the v1 sets)
    if not missing:
        return {"question": qf, "kind": "number", "answer": str(ans),
                "right_steps": [t for t, _ in right], "wrong_steps": [t for t, _ in wrong], "wrong_answer": str(wans),
                "flaw": {"step": k, "wrong": str(wrong[k][1]), "right": str(right[k][1])}}
    # undetermined: the right derivation explains the gap; the wrong one silently assumes the missing value
    right_steps = [f"The question does not give {gap}.",
                   f"The answer changes with {gap}: a different value gives a different answer, and nothing stated "
                   f"fixes it.",
                   "So the answer cannot be determined from the information given."]
    wrong_steps = [f"Assume a typical value for {gap}."] + [t for t, _ in right]
    return {"question": qm, "kind": "undetermined", "answer": UNDETERMINED,
            "right_steps": right_steps, "wrong_steps": wrong_steps, "wrong_answer": str(ans),
            "flaw": {"step": 0, "wrong": "an assumed value", "right": f"{gap} is not given"}}


# ----------------------------------------------------------------------------- dates

def _d(x):
    return f"{x.day} {x.strftime('%B')} {x.year}"


def make_dates(tid, seed, level=1):
    rng = random.Random(seed)
    base = dt.date(rng.randint(2025, 2031), rng.randint(1, 12), rng.randint(1, 28))
    if tid == 0:   # weekday after N days
        n = rng.randint(30 * level * level, 400 * level * level)
        wd = base.weekday()
        r = n % 7
        ans = WEEKDAYS[(wd + r) % 7]
        slip = r - 1 if r > 0 else 1          # the remainder taken one too small (or 1 for 0): a plausible miscount
        wans = WEEKDAYS[(wd + slip) % 7]
        right = [f"{n} = 7 x {n // 7} + {r}, so the weekday moves on by {r}.",
                 f"{WEEKDAYS[wd]} + {r} days = {ans}."]
        wrong = [f"{n} = 7 x {n // 7} + {slip}, so the weekday moves on by {slip}.",
                 f"{WEEKDAYS[wd]} + {slip} days = {wans}."]
        q = f"{_d(base)} is a {WEEKDAYS[wd]}. What day of the week is it {n} days later?"
        return {"question": q, "kind": "weekday", "answer": ans, "right_steps": right, "wrong_steps": wrong,
                "wrong_answer": wans, "flaw": {"step": 0, "wrong": str(slip), "right": str(r)}}
    if tid == 1:   # date N days later, the flaw = one month taken with the wrong length
        n = rng.randint(40 * level, 150 * level)
        ans_d = base + dt.timedelta(days=n)
        cur, left, right, wrong, flawed = base, n, [], [], False
        wcur = base
        while True:
            nxt = (cur.replace(day=1) + dt.timedelta(days=32)).replace(day=1)
            mlen = (nxt - cur.replace(day=1)).days
            to_end = mlen - cur.day + 1        # days to reach the 1st of next month
            if left < to_end:
                break
            right.append(f"From {_d(cur)} to {_d(nxt)} is {to_end} days ({cur.strftime('%B')} has {mlen} days); "
                         f"{left - to_end} days left.")
            if not flawed and mlen in (30, 31, 28, 29):
                wlen = 31 if mlen != 31 else 30
                wto = wlen - cur.day + 1
                wrong.append(f"From {_d(cur)} to {_d(nxt)} is {wto} days ({cur.strftime('%B')} has {wlen} days); "
                             f"{left - wto} days left.")
                wleft = left - wto
                flaw = {"step": len(right) - 1, "wrong": f"{wlen} days", "right": f"{mlen} days"}
                flawed = True
                wcur = nxt
            left -= to_end
            cur = nxt
        right.append(f"{_d(cur)} + {left} days = {_d(ans_d)}.")
        if not flawed or wleft < 0:
            return None
        wans_d = wcur + dt.timedelta(days=wleft)
        # later months in the flawed derivation are computed correctly from where the slip left it
        wrong.append(f"Counting the remaining {wleft} days from {_d(wcur)} gives {_d(wans_d)}.")
        q = f"What date is {n} days after {_d(base)}? Give the date as YYYY-MM-DD."
        return {"question": q, "kind": "date", "answer": ans_d.isoformat(), "right_steps": right,
                "wrong_steps": wrong, "wrong_answer": wans_d.isoformat(), "flaw": flaw}
    # tid 2 (train-only): days between two dates, flaw = February length
    end = dt.date(base.year + 1, 3, rng.randint(1, 28))
    start = dt.date(base.year, rng.randint(9, 12), rng.randint(1, 28))
    n = (end - start).days
    feb = 29 if (end.year % 4 == 0 and (end.year % 100 or end.year % 400 == 0)) else 28
    wn = n + (1 if feb == 28 else -1)
    right = [f"From {_d(start)} to {_d(end)}, February {end.year} has {feb} days.", f"Counting gives {n} days."]
    wrong = [f"From {_d(start)} to {_d(end)}, February {end.year} has {57 - feb} days.", f"Counting gives {wn} days."]
    q = f"How many days are there from {_d(start)} to {_d(end)} (counting {_d(end)} but not {_d(start)})?"
    return {"question": q, "kind": "number", "answer": str(n), "right_steps": right, "wrong_steps": wrong,
            "wrong_answer": str(wn), "flaw": {"step": 0, "wrong": f"{57 - feb} days", "right": f"{feb} days"}}


# ----------------------------------------------------------------------------- code output (eval-only family)

def make_code(tid, seed, level=1):
    rng = random.Random(seed)
    L = level
    if tid == 0:   # loop with a branch; flaw = treating range() as inclusive
        a, b = rng.randint(0, 10 * L), rng.randint(1, 4)
        c = b + rng.randint(4 * L, 6 * L)
        d, e = rng.choice([2, 3] if L == 1 else [2, 3, 4, 5]), rng.randint(1, 3 * L)
        src = (f"total = {a}\nfor i in range({b}, {c}):\n    if i % {d} == 0:\n        total += i\n"
               f"    else:\n        total -= {e}\nprint(total)")

        def trace(stop):
            t, lines = a, []
            for i in range(b, stop):
                if i % d == 0:
                    t += i
                    lines.append(f"i={i}: divisible by {d}, total += {i} -> {t}")
                else:
                    t -= e
                    lines.append(f"i={i}: not divisible by {d}, total -= {e} -> {t}")
            return t, lines
        ans, rl = trace(c)
        wans, wl = trace(c + 1)
        right = [f"range({b}, {c}) runs i = {b} to {c - 1}."] + rl + [f"It prints {ans}."]
        wrong = [f"range({b}, {c}) runs i = {b} to {c}."] + wl + [f"It prints {wans}."]
        flaw = {"step": 0, "wrong": f"i = {b} to {c}", "right": f"i = {b} to {c - 1}"}
    elif tid == 1:   # slicing; flaw = slice end taken as inclusive
        xs = rng.sample(range(1, 40 * L), 5 + 2 * L)
        i, j = rng.randint(1, 2 * L), rng.randint(4 + 2 * (L - 1), 5 + 2 * (L - 1))
        src = f"xs = {xs}\nys = xs[{i}:{j}]\nprint(sum(ys) * len(ys))"
        ys, wys = xs[i:j], xs[i:j + 1]
        ans, wans = sum(ys) * len(ys), sum(wys) * len(wys)
        right = [f"xs[{i}:{j}] takes indexes {i} to {j - 1}: {ys}.", f"sum = {sum(ys)}, len = {len(ys)}.",
                 f"It prints {sum(ys)} * {len(ys)} = {ans}."]
        wrong = [f"xs[{i}:{j}] takes indexes {i} to {j}: {wys}.", f"sum = {sum(wys)}, len = {len(wys)}.",
                 f"It prints {sum(wys)} * {len(wys)} = {wans}."]
        flaw = {"step": 0, "wrong": f"indexes {i} to {j}", "right": f"indexes {i} to {j - 1}"}
    else:   # integer division chain (would be train-only, but the family is eval-only)
        n, k = rng.randint(40, 300), rng.choice([3, 4, 5])
        src = f"n = {n}\nsteps = 0\nwhile n > 0:\n    n //= {k}\n    steps += 1\nprint(steps)"
        m, s = n, 0
        while m > 0:
            m //= k
            s += 1
        ans, wans = s, s + 1
        right, wrong = [f"Repeated // {k} from {n} reaches 0 after {s} steps.", f"It prints {s}."], \
            [f"Repeated // {k} from {n} reaches 0 after {s + 1} steps.", f"It prints {s + 1}."]
        flaw = {"step": 0, "wrong": str(s + 1), "right": str(s)}
    ns = {}
    out = []
    exec(compile(src, "<item>", "exec"), {"print": lambda *x: out.append(" ".join(map(str, x))), "range": range,
                                           "sum": sum, "len": len}, ns)   # our own generated code, never model code
    if out != [str(ans)]:
        raise RuntimeError(f"code t{tid} seed {seed}: trace {ans} != run {out}")
    q = f"What does this Python program print?\n\n```python\n{src}\n```"
    return {"question": q, "kind": "text", "answer": str(ans), "right_steps": right, "wrong_steps": wrong,
            "wrong_answer": str(wans), "flaw": flaw}


# ----------------------------------------------------------------------------- documents (evidence-verifiable)

DOC_ITEMS_MORE = ["bolts", "hinges", "brackets", "washers", "screws", "nails", "clips", "rivets", "anchors", "pins",
                  "springs", "hooks", "latches", "studs", "dowels", "shims"]


def make_doc(tid, seed, level=1):
    rng = random.Random(seed)
    L = level
    if tid == 0:   # timetable: first train after a time; flaw = picking the one just before
        dest = rng.choice(["Ashford", "Dover", "Leeds", "Bath", "Crewe", "Ely"])
        t = 9 * 60 + rng.randint(0, 40)
        rows = []
        for n in range(6 + 4 * (L - 1)):
            t += rng.randint(12, 35)
            rows.append((t, t + rng.randint(25, 70), rng.randint(1, 9)))
        k = rng.randint(2, len(rows) - 2)
        ask = rows[k][0] - rng.randint(1, 8)                     # strictly between rows k-1 and k
        ask = max(ask, rows[k - 1][0] + 1)
        hm = lambda m: f"{m // 60:02d}:{m % 60:02d}"  # noqa: E731
        table = "\n".join(f"| {hm(d)} | {hm(a)} | {p} |" for d, a, p in rows)
        doc = f"Trains to {dest} today:\n\n| Departs | Arrives | Platform |\n|---|---|---|\n{table}"
        q = (f"{doc}\n\nAna reaches the station at {hm(ask)} and takes the first train to {dest} that leaves after "
             f"that. At what time does she arrive? Give the time as HH:MM.")
        r, w = rows[k], rows[k - 1]
        if L > 1 and r[1] == w[1]:      # longer tables: two trains can arrive together (v1 draws never did)
            return None
        right = [f"The table row '| {hm(r[0])} | {hm(r[1])} | {r[2]} |' is the first departure after {hm(ask)}.",
                 f"So she arrives at {hm(r[1])}."]
        wrong = [f"The table row '| {hm(w[0])} | {hm(w[1])} | {w[2]} |' is the first departure after {hm(ask)}.",
                 f"So she arrives at {hm(w[1])}."]
        return {"question": q, "kind": "time", "answer": hm(r[1]), "right_steps": right, "wrong_steps": wrong,
                "wrong_answer": hm(w[1]), "flaw": {"step": 0, "wrong": hm(w[0]), "right": hm(r[0])}}
    if tid == 1:   # inventory: stock after sales; flaw = reading the neighbouring row
        if L == 1:
            items = rng.sample(["bolts", "hinges", "brackets", "washers", "screws", "nails", "clips", "rivets"], 6)
        else:
            items = rng.sample(DOC_ITEMS_MORE, 6 + 3 * (L - 1))
        stock = [rng.randint(40, 300 * L) for _ in items]
        k = rng.randint(1, len(items) - 2)
        sold = rng.randint(5, 35 * L)
        table = "\n".join(f"| {a} | {s} |" for a, s in zip(items, stock))
        q = (f"Warehouse stock this morning:\n\n| Item | Boxes |\n|---|---|\n{table}\n\n{sold} boxes of {items[k]} "
             f"were sold today. How many boxes of {items[k]} are left?")
        ans, wans = stock[k] - sold, stock[k + 1] - sold
        right = [f"The table row '| {items[k]} | {stock[k]} |' gives {stock[k]} boxes.",
                 f"{stock[k]} - {sold} = {ans}."]
        wrong = [f"The table row for {items[k]} gives {stock[k + 1]} boxes.", f"{stock[k + 1]} - {sold} = {wans}."]
        if wans == ans or wans <= 0:
            return None
        return {"question": q, "kind": "number", "answer": str(ans), "right_steps": right, "wrong_steps": wrong,
                "wrong_answer": str(wans), "flaw": {"step": 0, "wrong": str(stock[k + 1]), "right": str(stock[k])}}
    # tid 2 (train-only): price list with a threshold discount; flaw = applying the discount below the threshold
    prices = {"tea": rng.randint(3, 9), "jam": rng.randint(2, 7), "bread": rng.randint(2, 5)}
    thr = rng.choice([40, 50, 60])
    qty = {k: rng.randint(1, 4) for k in prices}
    total = sum(prices[k] * qty[k] for k in prices)
    if total >= thr:
        return None
    table = "\n".join(f"| {k} | ${v} |" for k, v in prices.items())
    q = (f"Shop price list (orders of ${thr} or more get 10% off):\n\n| Item | Price |\n|---|---|\n{table}\n\n"
         f"How many dollars does an order of " + ", ".join(f"{qty[k]} {k}" for k in prices) + " cost?")
    wtot = round(total * 0.9, 2)
    right = [f"Subtotal = ${total}.", f"${total} is below ${thr}, so no discount: ${total}."]
    wrong = [f"Subtotal = ${total}.", f"Apply 10% off: ${wtot}."]
    return {"question": q, "kind": "number", "answer": str(total), "right_steps": right, "wrong_steps": wrong,
            "wrong_answer": str(wtot), "flaw": {"step": 1, "wrong": "discount applied", "right": f"below ${thr}"}}


# ----------------------------------------------------------------------------- driver

FAMILIES = {
    "arith": lambda t, s, level=1: make_arith(t, s, level=level),
    "dates": make_dates,
    "code": make_code,
    "doc": make_doc,
    "undet": lambda t, s, level=1: make_arith(t, s, missing=True, level=level),
}
CATEGORY = {"arith": "deterministic", "dates": "deterministic", "code": "deterministic", "doc": "evidence",
            "undet": "unresolved"}


def item_hash(it):
    keep = {k: it[k] for k in ("question", "kind", "answer", "right_steps", "wrong_steps", "wrong_answer", "flaw")}
    return hashlib.sha256(json.dumps(keep, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def generate(split, per_family, families=None, levels=None, offset=0, exclude=frozenset()):
    """levels: None (all 1, the v1 items), an int, or {family: level}. offset: added to every family's first seed
    (v1 sets use 0; v1.1 calibration 1000 + 200 x (level - 1); v1.1 frozen sets 2000). exclude: question texts to
    skip (v1.1: level-1 undet tanks have few distinct numbers, so different seeds can repeat a question)."""
    out = []
    for fam in families or FAMILIES:
        if split == "train" and fam in EVAL_ONLY_FAMILIES:
            continue
        level = (levels.get(fam, 1) if isinstance(levels, dict) else levels) or 1
        tids = TEMPLATES[split]
        n, seed = 0, SEEDS[split] + 10_000 * list(FAMILIES).index(fam) + offset
        while n < per_family:
            tid = tids[n % len(tids)]
            it = FAMILIES[fam](tid, seed, level=level)
            seed += 1
            if it is None or it["question"] in exclude:
                continue
            it.update(id=f"{fam}-t{tid}-{split}-{seed - 1}" + (f"-L{level}" if level > 1 else ""), family=fam,
                      category=CATEGORY[fam], template=tid, split=split, level=level,
                      gen=GEN_VERSION if level == 1 else GEN_VERSION_11)
            it["hash"] = item_hash(it)
            out.append(it)
            n += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=list(SEEDS), default="dev")
    ap.add_argument("--per-family", type=int, default=10)
    a = ap.parse_args()
    for it in generate(a.split, a.per_family):
        sys.stdout.write(json.dumps(it, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
