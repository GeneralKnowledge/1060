"""Real-use-case tasks: a small but complete tool, built end to end by the agent.

Same shape as tasks.py (spec / hidden / reference), plus `max_steps`, because a whole CLI tool
needs more actions than a single function. The hidden tests drive the program the way a
person would: as a command, through subprocess, with its own data file.
"""

BUDGET_SPEC = """Build a command-line expense tracker, `budget.py`, used as `python3 budget.py <command> ...` (use argparse).

Data is kept as JSON in the file named by the environment variable BUDGET_FILE, or `budget.json` in the
current folder if it is not set. A missing file means there are no expenses yet.

Commands:
- `add AMOUNT CATEGORY [--note TEXT] [--date YYYY-MM-DD]`
  AMOUNT is a positive number with at most 2 decimal places (12, 4.5 and 3.99 are fine; 0, -5, 1.234 and abc are not).
  The category is stored in lower case. The date defaults to today. The new expense gets ID 1 if there are none,
  otherwise one more than the highest existing ID.
  Prints `Added #ID: AMOUNT CATEGORY`, e.g. `Added #1: 12.50 food` (amounts are always printed with 2 decimals).
- `list [--month YYYY-MM] [--category C]`
  Prints one line per matching expense, sorted by date and then by ID: `#ID DATE CATEGORY AMOUNT`, followed by
  ` NOTE` if the expense has a note. Example: `#2 2026-03-05 food 4.50 lunch`. The category filter ignores case.
  If nothing matches, prints `No expenses.`
- `summary [--month YYYY-MM]`
  Prints one line per category, `CATEGORY: TOTAL`, largest total first (ties by category name), then a last line
  `TOTAL: TOTAL`. If nothing matches, prints `No expenses.`
- `delete ID`
  Removes the expense and prints `Deleted #ID`.

Errors (a bad amount, a bad date such as 2026-02-30, an unknown ID): print a message to stderr, exit with a
non-zero code and leave the data file unchanged.
Money must add up exactly: adding 0.10 three times gives a total of 0.30 (use Decimal or whole cents, not float sums).
Write tests for it too."""

BUDGET_HIDDEN = r'''
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import date


class Budget(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.file = os.path.join(self.dir, "data.json")

    def cli(self, *args, ok=True):
        env = dict(os.environ, BUDGET_FILE=self.file)
        p = subprocess.run([sys.executable, "budget.py", *args], capture_output=True, text=True, env=env, timeout=20)
        if ok:
            self.assertEqual(p.returncode, 0, f"{args}: {p.stderr}")
        return p

    def out(self, *args):
        return self.cli(*args).stdout.strip().splitlines()

    def test_add_and_list(self):
        self.assertEqual(self.out("add", "12.5", "Food", "--date", "2026-03-01"), ["Added #1: 12.50 food"])
        self.assertEqual(self.out("add", "4.5", "food", "--note", "lunch", "--date", "2026-03-05"),
                         ["Added #2: 4.50 food"])
        self.assertEqual(self.out("add", "30", "travel", "--date", "2026-02-27"), ["Added #3: 30.00 travel"])
        self.assertEqual(self.out("list"), ["#3 2026-02-27 travel 30.00", "#1 2026-03-01 food 12.50",
                                            "#2 2026-03-05 food 4.50 lunch"])

    def test_default_date_is_today(self):
        self.cli("add", "1", "misc")
        self.assertEqual(self.out("list"), [f"#1 {date.today().isoformat()} misc 1.00"])

    def test_filters(self):
        self.cli("add", "10", "food", "--date", "2026-03-01")
        self.cli("add", "20", "rent", "--date", "2026-03-02")
        self.cli("add", "5", "food", "--date", "2026-04-01")
        self.assertEqual(self.out("list", "--month", "2026-03"), ["#1 2026-03-01 food 10.00", "#2 2026-03-02 rent 20.00"])
        self.assertEqual(self.out("list", "--category", "FOOD"), ["#1 2026-03-01 food 10.00", "#3 2026-04-01 food 5.00"])
        self.assertEqual(self.out("list", "--month", "2026-03", "--category", "food"), ["#1 2026-03-01 food 10.00"])
        self.assertEqual(self.out("list", "--month", "2025-01"), ["No expenses."])

    def test_empty(self):
        self.assertEqual(self.out("list"), ["No expenses."])
        self.assertEqual(self.out("summary"), ["No expenses."])

    def test_summary(self):
        self.cli("add", "10", "food", "--date", "2026-03-01")
        self.cli("add", "25", "rent", "--date", "2026-03-02")
        self.cli("add", "15", "food", "--date", "2026-03-03")
        self.cli("add", "7", "books", "--date", "2026-03-04")
        self.cli("add", "7", "art", "--date", "2026-03-04")
        self.cli("add", "99", "rent", "--date", "2026-04-01")
        self.assertEqual(self.out("summary", "--month", "2026-03"),
                         ["food: 25.00", "rent: 25.00", "art: 7.00", "books: 7.00", "TOTAL: 64.00"])
        self.assertEqual(self.out("summary")[0], "rent: 124.00")
        self.assertEqual(self.out("summary")[-1], "TOTAL: 163.00")

    def test_exact_money(self):
        for _ in range(3):
            self.cli("add", "0.10", "x", "--date", "2026-01-01")
        self.cli("add", "0.2", "y", "--date", "2026-01-01")
        self.assertEqual(self.out("summary"), ["x: 0.30", "y: 0.20", "TOTAL: 0.50"])

    def test_delete_and_ids(self):
        self.cli("add", "1", "a", "--date", "2026-01-01")
        self.cli("add", "2", "b", "--date", "2026-01-02")
        self.cli("add", "3", "c", "--date", "2026-01-03")
        self.assertEqual(self.out("delete", "2"), ["Deleted #2"])
        self.assertEqual(self.out("list"), ["#1 2026-01-01 a 1.00", "#3 2026-01-03 c 3.00"])
        self.assertEqual(self.out("add", "4", "d", "--date", "2026-01-04"), ["Added #4: 4.00 d"])
        self.assertEqual(self.out("delete", "1"), ["Deleted #1"])

    def test_errors_leave_data_alone(self):
        self.cli("add", "5", "food", "--date", "2026-01-01")
        with open(self.file) as f:
            before = f.read()
        for args in (["add", "0", "food"], ["add", "-5", "food"], ["add", "1.234", "food"], ["add", "abc", "food"],
                     ["add", "5", "food", "--date", "2026-02-30"], ["add", "5", "food", "--date", "yesterday"],
                     ["delete", "99"]):
            p = self.cli(*args, ok=False)
            self.assertNotEqual(p.returncode, 0, args)
            self.assertTrue(p.stderr.strip(), f"{args}: nothing on stderr")
            with open(self.file) as f:
                self.assertEqual(f.read(), before, args)
        self.assertEqual(self.out("list"), ["#1 2026-01-01 food 5.00"])

    def test_default_file(self):
        env = {k: v for k, v in os.environ.items() if k != "BUDGET_FILE"}
        here = os.getcwd()
        script = os.path.join(here, "budget.py")
        p = subprocess.run([sys.executable, script, "add", "3", "tea", "--date", "2026-01-01"], cwd=self.dir,
                           capture_output=True, text=True, env=env, timeout=20)
        self.assertEqual(p.returncode, 0, p.stderr)
        with open(os.path.join(self.dir, "budget.json")) as f:
            json.load(f)
'''

BUDGET_REF = r'''
import argparse
import json
import os
import sys
from datetime import date
from decimal import Decimal, InvalidOperation


def fail(msg):
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(1)


def path():
    return os.environ.get("BUDGET_FILE", "budget.json")


def load():
    try:
        with open(path()) as f:
            return json.load(f)
    except FileNotFoundError:
        return []


def save(items):
    with open(path(), "w") as f:
        json.dump(items, f, indent=1)


def cents(text):
    try:
        d = Decimal(text)
    except InvalidOperation:
        fail(f"bad amount {text!r}")
    if not d.is_finite() or d <= 0 or d != d.quantize(Decimal("0.01")):
        fail(f"bad amount {text!r}")
    return int(d * 100)


def money(c):
    return f"{c // 100}.{c % 100:02d}"


def check_date(text):
    try:
        return date.fromisoformat(text).isoformat() if len(text) == 10 else fail(f"bad date {text!r}")
    except ValueError:
        fail(f"bad date {text!r}")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="budget")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("amount")
    a.add_argument("category")
    a.add_argument("--note", default="")
    a.add_argument("--date")
    ls = sub.add_parser("list")
    ls.add_argument("--month")
    ls.add_argument("--category")
    sm = sub.add_parser("summary")
    sm.add_argument("--month")
    d = sub.add_parser("delete")
    d.add_argument("id", type=int)
    args = ap.parse_args(argv)
    items = load()
    if args.cmd == "add":
        c = cents(args.amount)
        day = check_date(args.date) if args.date else date.today().isoformat()
        new = {"id": max((i["id"] for i in items), default=0) + 1, "date": day, "category": args.category.lower(),
               "cents": c, "note": args.note}
        items.append(new)
        save(items)
        print(f"Added #{new['id']}: {money(c)} {new['category']}")
        return
    if args.cmd == "delete":
        if not any(i["id"] == args.id for i in items):
            fail(f"no expense #{args.id}")
        save([i for i in items if i["id"] != args.id])
        print(f"Deleted #{args.id}")
        return
    sel = [i for i in items if not args.month or i["date"].startswith(args.month + "-")]
    if args.cmd == "list":
        if args.category:
            sel = [i for i in sel if i["category"] == args.category.lower()]
        if not sel:
            print("No expenses.")
        for i in sorted(sel, key=lambda i: (i["date"], i["id"])):
            print(f"#{i['id']} {i['date']} {i['category']} {money(i['cents'])}" + (f" {i['note']}" if i["note"] else ""))
        return
    if not sel:
        print("No expenses.")
        return
    tot = {}
    for i in sel:
        tot[i["category"]] = tot.get(i["category"], 0) + i["cents"]
    for cat, c in sorted(tot.items(), key=lambda kv: (-kv[1], kv[0])):
        print(f"{cat}: {money(c)}")
    print(f"TOTAL: {money(sum(tot.values()))}")


if __name__ == "__main__":
    main()
'''

PROJECT_TASKS = [
    {"id": "budget_cli", "level": 4, "max_steps": 30, "max_s": 900, "spec": BUDGET_SPEC, "hidden": BUDGET_HIDDEN,
     "reference": {"budget.py": BUDGET_REF}},
]
