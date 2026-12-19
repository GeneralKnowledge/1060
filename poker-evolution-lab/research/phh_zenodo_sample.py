"""PHH Zenodo audit without the full download (exploratory).

Inputs (made outside the repo, see results/phh_zenodo_manifest.md):
  <dir>/listing.json   [[path, size], ...] from the 7z header (range requests only)
  <dir>/u<k>.txt       decompressed head of solid block k (first 6 MB packed)
Writes results/phh_zenodo_sample.json with per-block filter counts.
Run with python -I; the inputs are untrusted data and are only parsed as TOML.
"""
import collections, json, math, re, sys, tomllib

BLOCK_HEAD = {54: "FTP 25NL", 55: "IPN 200NL", 56: "ONG 200NL",
              57: "PS 200NL", 58: "PS 400NL", 59: "PTY 200NL"}


def hands(path):
    t = open(path, encoding="utf-8", errors="replace").read()
    parts = re.split(r"\n(?=\[\d+\]\n)", t)[:-1]  # last one is truncated
    return [tomllib.loads(p.split("\n", 1)[1]) for p in parts]


def block_stats(hs):
    tmax = collections.defaultdict(int)
    for h in hs:
        tmax[h.get("table")] = max(tmax[h.get("table")], len(h["players"]))
    c = collections.Counter(hands=len(hs))
    for h in hs:
        if "seat_count" in h:
            c["seat_count_field"] += 1
            six = h["seat_count"] == 6
        else:  # inferred: table never seen with >6 players in the sample
            six = h.get("table") is not None and tmax[h.get("table")] <= 6
        st = h["starting_stacks"]
        bb = max(h["blinds_or_straddles"])
        if any(math.isinf(x) for x in st):
            c["stack_unknown"] += 1
            continue
        if h["variant"] != "NT" or not six:
            continue
        deep = all(s / bb >= 80 for s in st)
        sd = any(re.match(r"p\d+ sm [2-9TJQKA]", a) for a in h["actions"])
        c["sixmax"] += 1
        c["sixmax_6players"] += len(st) == 6
        c["strict_6p_80bb"] += len(st) == 6 and deep
        c["strict_6p_80bb_showdown"] += len(st) == 6 and deep and sd
        c["sixmax_showdown"] += sd
    return dict(c)


def main(d):
    listing = json.load(open(f"{d}/listing.json"))
    top = collections.Counter(); topb = collections.Counter()
    for n, s in listing:
        p = n.split("/"); k = p[1] if len(p) > 2 else "single files"
        top[k] += 1; topb[k] += s or 0
    out = {"listing": {k: {"files": top[k], "bytes": topb[k]} for k in top},
           "blocks": {}}
    for k, label in BLOCK_HEAD.items():
        s = block_stats(hands(f"{d}/u{k}.txt"))
        s["head_of"] = label
        out["blocks"][k] = s
        print(k, label, s)
    json.dump(out, open("results/phh_zenodo_sample.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/phh-sample")
