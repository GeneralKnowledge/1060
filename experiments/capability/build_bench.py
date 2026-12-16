#!/usr/bin/env python3
"""Build the frozen Bonsai capability benchmark v1 from pinned public sources.

  python build_bench.py --cache DIR            # download (sha256-checked), build items, verify against frozen_v1.json
  python build_bench.py --cache DIR --freeze   # (once) write frozen_v1.json: the item ids and hashes of every pool

Item texts are NOT committed (the repo is public; test items stay out of it). They are rebuilt from the pinned
source files on each machine, and frozen_v1.json makes any difference a hard error.

Pools per task:  eval  = the frozen benchmark (never used to tune anything)
                 dev   = disjoint items for tuning prompts, thresholds, verifiers and calibration
The 'core' tier is the first CORE[task] eval items in frozen order (a fixed subset, comparable across runs).
Needs pyarrow (run_capability.sh makes a venv).
"""
import argparse
import hashlib
import json
import random
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN = HERE / "frozen_v1.json"
HF = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
GR = "https://raw.githubusercontent.com/google-research/google-research/{rev}/instruction_following_eval/{path}"

SOURCES = {
    "gsm8k_test": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/test-00000-of-00001.parquet",
                   "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"),
    "gsm8k_train": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "main/train-00000-of-00001.parquet",
                    "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d"),
    "math500": ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "test.jsonl",
                "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"),
    "mbppplus": ("evalplus/mbppplus", "b2d74c91837c3f2a20c1299ae98133cbe7cfa077",
                 "data/test-00000-of-00001-d5781c9c51e02795.parquet",
                 "dc20030b3788fccf617444edcb34138ef13d7e4fafd17bfcb8c1279dbb12399b"),
    "mmlupro": ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", "data/test-00000-of-00001.parquet",
                "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"),
    "zebra": ("WildEval/ZebraLogic", "0a473f5a0054835754ed156d5a79c6ce27178bb1", "grid_mode/test-00000-of-00001.parquet",
              "545cd5cce9c54575c7f74769b8f1250b8bb94f5745519c83b99b8db01f95924d"),
    "ifeval": ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", "ifeval_input_data.jsonl",
               "6a85310ca8ce15eff755aa08a3a4ff931c7e273e7515ebb3c492ea85fd8288f2"),
    "trivia": ("mandarjoshi/trivia_qa", "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f",
               "rc.nocontext/validation-00000-of-00001.parquet",
               "48a5005c0eb4f8a4ae5b9868644297fd5bf1e694aeb3dc9c8ab958cac0d5b201"),
    "hotpot": ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab",
               "distractor/validation-00000-of-00001.parquet",
               "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6"),
}
IFEVAL_REV = "4f8b1d34ffe4f6440b4ed5a14af16b22699e8546"   # google-research, Apache-2.0
IFEVAL_CODE = {
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
}

# eval / dev / core sizes per task
SIZES = {
    "gsm8k":        (500, 200, 150),
    "math500":      (350, 150, 120),
    "mbppplus":     (300, 78, 100),
    "mmlupro_stem": (300, 150, 100),
    "mmlupro_know": (300, 150, 100),
    "zebra":        (200, 100, 60),
    "ifeval":       (400, 141, 150),
    "trivia":       (300, 200, 150),
    "hotpot":       (300, 200, 100),
}
STEM = {"math", "physics", "chemistry", "engineering", "computer science", "biology"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def fetch(url, dst, want):
    if not dst.exists() or sha(dst.read_bytes()) != want:
        tmp = dst.with_suffix(dst.suffix + ".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(dst)
    got = sha(dst.read_bytes())
    if got != want:
        sys.exit(f"sha256 mismatch for {dst}: {got}")
    return dst


def rows(path):
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    import pyarrow.parquet as pq
    return pq.read_table(path).to_pylist()


def dedupe(items):
    seen, out = set(), []
    for x in items:
        if x["id"] not in seen:
            seen.add(x["id"])
            out.append(x)
    return out


def split(items, n_eval, n_dev, seed):
    order = sorted(dedupe(items), key=lambda x: x["id"])
    random.Random(seed).shuffle(order)
    return order[:n_eval], order[n_eval:n_eval + n_dev]


def stratified(items, key, n, seed):
    """Round-robin over strata in a seeded order, so a prefix of the list keeps the mix."""
    rng = random.Random(seed)
    groups = {}
    for it in sorted(dedupe(items), key=lambda x: x["id"]):
        groups.setdefault(key(it), []).append(it)
    for g in groups.values():
        rng.shuffle(g)
    names = sorted(groups)
    rng.shuffle(names)
    out = []
    while len(out) < n and any(groups.values()):
        for k in names:
            if groups[k] and len(out) < n:
                out.append(groups[k].pop())
    return out, [x for g in names for x in groups[g]]


def build(raw):
    T = {}
    # GSM8K: eval from test, dev from train
    def gsm(r, i, pre):
        return {"id": f"{pre}{i}", "question": r["question"], "answer": r["answer"].split("####")[-1].strip().replace(",", "")}
    test = [gsm(r, i, "test-") for i, r in enumerate(rows(raw["gsm8k_test"]))]
    train = [gsm(r, i, "train-") for i, r in enumerate(rows(raw["gsm8k_train"]))]
    T["gsm8k"] = (split(test, SIZES["gsm8k"][0], 0, "gsm8k")[0], split(train, SIZES["gsm8k"][1], 0, "gsm8k-dev")[0])
    # MATH-500: stratified by level so the core prefix keeps the difficulty mix
    m = [{"id": r["unique_id"], "problem": r["problem"], "answer": r["answer"], "level": r["level"],
          "subject": r["subject"]} for r in rows(raw["math500"])]
    ev, rest = stratified(m, lambda x: x["level"], SIZES["math500"][0], "math500")
    T["math500"] = (ev, rest[:SIZES["math500"][1]])
    # MBPP+: test split only (378): eval 300, dev 78
    mb = [{"id": str(r["task_id"]), "prompt": r["prompt"], "test_list": r["test_list"], "test": r["test"],
           "test_imports": r["test_imports"]} for r in rows(raw["mbppplus"])]
    T["mbppplus"] = split(mb, *SIZES["mbppplus"][:2], "mbppplus")
    # MMLU-Pro: STEM vs the rest, stratified by category
    mp = [{"id": str(r["question_id"]), "question": r["question"], "options": r["options"], "answer": r["answer"],
           "category": r["category"]} for r in rows(raw["mmlupro"])]
    for name, sel in (("mmlupro_stem", lambda c: c in STEM), ("mmlupro_know", lambda c: c not in STEM)):
        pool = [x for x in mp if sel(x["category"])]
        n_e, n_d, _ = SIZES[name]
        ev, rest = stratified(pool, lambda x: x["category"], n_e, name)
        T[name] = (ev, stratified(rest, lambda x: x["category"], n_d, name + "-dev")[0])
    # ZebraLogic grid: stratified by size (25 sizes, 2x2 .. 6x6)
    z = [{"id": r["id"], "size": r["size"], "puzzle": r["puzzle"], "solution": r["solution"]} for r in rows(raw["zebra"])]
    ev, rest = stratified(z, lambda x: x["size"], SIZES["zebra"][0], "zebra")
    T["zebra"] = (ev, stratified(rest, lambda x: x["size"], SIZES["zebra"][1], "zebra-dev")[0])
    # IFEval
    ie = [{"id": str(r["key"]), "key": r["key"], "prompt": r["prompt"], "instruction_id_list": r["instruction_id_list"],
           "kwargs": r["kwargs"]} for r in rows(raw["ifeval"])]
    T["ifeval"] = split(ie, *SIZES["ifeval"][:2], "ifeval")
    # TriviaQA rc.nocontext validation
    tq = [{"id": r["question_id"], "question": r["question"], "aliases": r["answer"]["aliases"] + [r["answer"]["value"]]}
          for r in rows(raw["trivia"])]
    T["trivia"] = split(tq, *SIZES["trivia"][:2], "trivia")
    # HotpotQA distractor validation, stratified by type (bridge / comparison)
    hp = [{"id": r["id"], "question": r["question"], "answer": r["answer"], "type": r["type"], "level": r["level"],
           "context": r["context"]} for r in rows(raw["hotpot"])]
    ev, rest = stratified(hp, lambda x: x["type"], SIZES["hotpot"][0], "hotpot")
    T["hotpot"] = (ev, stratified(rest, lambda x: x["type"], SIZES["hotpot"][1], "hotpot-dev")[0])
    return T


def item_hash(it):
    return sha(json.dumps(it, sort_keys=True, ensure_ascii=False).encode())[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    cache = Path(a.cache).expanduser()
    (cache / "raw").mkdir(parents=True, exist_ok=True)
    raw = {}
    for k, (repo, rev, path, want) in SOURCES.items():
        raw[k] = fetch(HF.format(repo=repo, rev=rev, path=path), cache / "raw" / f"{k}{Path(path).suffix}", want)
    pkg = cache / "ifeval_code" / "instruction_following_eval"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("")
    for f, want in IFEVAL_CODE.items():
        fetch(GR.format(rev=IFEVAL_REV, path=f), pkg / f, want)
    T = build(raw)
    man = {"version": "capability-bench-v1", "sources": {k: dict(zip(("repo", "revision", "path", "sha256"), v))
                                                         for k, v in SOURCES.items()},
           "ifeval_code": {"repo": "google-research/google-research", "revision": IFEVAL_REV, "files": IFEVAL_CODE},
           "tasks": {}}
    items_dir = cache / "items"
    items_dir.mkdir(exist_ok=True)
    for name, (ev, dev) in T.items():
        evs, devs = {x["id"] for x in ev}, {x["id"] for x in dev}
        assert not evs & devs, f"{name}: eval/dev overlap"
        assert len(ev) == SIZES[name][0], f"{name}: {len(ev)} eval items"
        man["tasks"][name] = {"core": SIZES[name][2],
                              "eval": [[x["id"], item_hash(x)] for x in ev],
                              "dev": [[x["id"], item_hash(x)] for x in dev]}
        for pool, its in (("eval", ev), ("dev", dev)):
            with open(items_dir / f"{name}.{pool}.jsonl", "w") as f:
                for x in its:
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
    if a.freeze:
        FROZEN.write_text(json.dumps(man, indent=0) + "\n")
        print(f"wrote {FROZEN}")
    else:
        fz = json.loads(FROZEN.read_text())
        for name, t in man["tasks"].items():
            if fz["tasks"].get(name) != t:
                sys.exit(f"{name}: items differ from the frozen benchmark {FROZEN.name}")
        print("items match frozen_v1.json")
    for name, t in man["tasks"].items():
        print(f"  {name:13s} eval {len(t['eval']):4d}  dev {len(t['dev']):4d}  core {t['core']}")
    print(f"items: {items_dir}\nifeval checker: {cache / 'ifeval_code'}")


if __name__ == "__main__":
    main()
