#!/usr/bin/env python3
"""Pick and download a test set of photos from the Unsplash Lite dataset (25k photos).

    fetch_unsplash.py DATA_DIR [--n 16] [--seed 1] [--width 768]

The photo list (photos.tsv, 9 MB) comes from a Hugging Face mirror of the official Lite release, pinned to one
revision and checked by sha256. The photos themselves come from images.unsplash.com (imgix), resized server-side
to --width pixels wide. Writes DATA_DIR/photos.tsv (or --tsv), DATA_DIR/img/<photo_id>.jpg and DATA_DIR/manifest.jsonl
(id, file, page URL, photographer, Unsplash's own description + AI caption as a reference text).

Licence: the Lite dataset terms (TERMS.md in the dataset) allow downloading and storing the photos for internal
use, and forbid disclosing, publishing or redistributing them. So the photos stay in DATA_DIR on the laptop,
outside the git checkout, and are never committed or published. Generated images and text are ours.

Picking: a seeded random sample, spread over the dataset by taking one photo per equal slice, skipping photos
without a description and very wide or tall ones (aspect outside 0.5-2).
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
import urllib.request

TSV_URL = ("https://huggingface.co/datasets/image-search-2/unsplash_lite_image_dataset/resolve/"
           "c9ab866576b08dd92819e413fc0b3853757da304/photos.tsv000")
TSV_SHA = "1f2d4d7cd8f73043db34a5ca2c90114814353895c1b9f2205734098b7c9df395"
UA = {"User-Agent": "i2t2i-test/1.0"}


def get(url, path, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r, open(path + ".part", "wb") as f:
                f.write(r.read())
            os.replace(path + ".part", path)
            return True
        except Exception as e:   # noqa: BLE001
            print(f"  {url[:80]}: {e} (try {i + 1}/{tries})", file=sys.stderr)
            time.sleep(2 * (i + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--tsv", help="where photos.tsv is kept (downloaded there if missing; default DATA_DIR/photos.tsv)")
    ap.add_argument("--list-only", action="store_true", help="write the manifest, download no photos")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.data, "img"), exist_ok=True)
    tsv = a.tsv or os.path.join(a.data, "photos.tsv")
    if not os.path.exists(tsv):
        os.makedirs(os.path.dirname(os.path.abspath(tsv)), exist_ok=True)
        print("downloading the Unsplash Lite photo list (9 MB)")
        if not get(TSV_URL, tsv):
            sys.exit("could not download photos.tsv")
    if hashlib.sha256(open(tsv, "rb").read()).hexdigest() != TSV_SHA:
        sys.exit(f"{tsv}: sha256 mismatch")
    csv.field_size_limit(1 << 24)
    rows = list(csv.DictReader(open(tsv, newline="", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
    ok = [r for r in rows if (r.get("photo_description") or r.get("ai_description"))
          and r.get("photo_image_url", "").startswith("https://images.unsplash.com/")
          and 0.5 <= float(r.get("photo_aspect_ratio") or 0) <= 2.0]
    rng = random.Random(a.seed)
    step = len(ok) / a.n
    pick = [ok[int(i * step) + rng.randrange(max(1, int(step)))] for i in range(a.n)]
    print(f"{len(rows)} photos in the list, {len(ok)} usable, picked {len(pick)} (seed {a.seed})")
    man, t0, nbytes = [], time.time(), 0
    for r in pick:
        pid = r["photo_id"]
        f = os.path.join(a.data, "img", f"u_{pid}.jpg")   # prefix: some ids start with "-"
        if not a.list_only and not os.path.exists(f):
            if not get(f"{r['photo_image_url']}?w={a.width}&q=85&fm=jpg&fit=max", f):
                continue
        if os.path.exists(f):
            nbytes += os.path.getsize(f)
        man.append({"id": pid, "file": f, "page": r["photo_url"],
                    "photographer": f"{r['photographer_first_name']} {r['photographer_last_name']}".strip(),
                    "description": r.get("photo_description") or "", "ai_description": r.get("ai_description") or "",
                    "aspect": float(r["photo_aspect_ratio"])})
    with open(os.path.join(a.data, "manifest.jsonl"), "w") as out:
        for m in man:
            out.write(json.dumps(m) + "\n")
    print(f"{len(man)} photos in {a.data}/img ({nbytes / 1e6:.1f} MB, {time.time() - t0:.0f} s)")
    sys.exit(0 if len(man) == a.n else 1)


if __name__ == "__main__":
    main()
