#!/usr/bin/env python3
"""Glue for run_i2t2i.sh: turn captions into image jobs, generated images into judge pairs, and results into a
summary + a local contact sheet.

    pipeline.py jobs   MANIFEST CAPTIONS OUTDIR JOBS.jsonl [--area 512] [--i2i 0.6] [--edit 0.95]
    pipeline.py pairs  MANIFEST CAPTIONS JOBS.jsonl PAIRS.jsonl
    pipeline.py report MANIFEST CAPTIONS JOBS.jsonl JUDGED.jsonl SDLOG OUTDIR

Per photo, three jobs:
  t2i   the 9B's caption alone -> Z-Image (pure image -> text -> image: only the words carry the photo)
  i2i   the caption + the photo as the starting point, strength --i2i (how much is redrawn)
  edit  the 9B's edited caption + the photo, strength --edit (the photo with one change)
"""
import html
import json
import os
import random
import re
import statistics
import sys


def load(path):
    try:
        return [json.loads(line) for line in open(path) if line.strip()]
    except FileNotFoundError:
        return []


def size_for(aspect, area):
    """W x H with about area^2 pixels, the photo's aspect ratio, both multiples of 64."""
    w = round((area * area * aspect) ** 0.5 / 64) * 64
    h = round((area * area / aspect) ** 0.5 / 64) * 64
    return max(256, w), max(256, h)


def jobs(man_f, cap_f, outdir, out_f, area=512, s_i2i=0.6, s_edit=0.95):
    caps = {c["id"]: c for c in load(cap_f)}
    out = []
    for k, m in enumerate(load(man_f)):
        c = caps.get(m["id"], {})
        if not c.get("caption"):
            continue
        w, h = size_for(m["aspect"], area)
        base = {"id": m["id"], "width": w, "height": h, "seed": 1000 + k}
        out.append({**base, "kind": "t2i", "prompt": c["caption"], "init": "", "strength": 1.0})
        out.append({**base, "kind": "i2i", "prompt": c["caption"], "init": m["file"], "strength": s_i2i})
        if c.get("edit_prompt"):
            out.append({**base, "kind": "edit", "prompt": c["edit_prompt"], "init": m["file"], "strength": s_edit, "change": c.get("change", "")})
    for j in out:
        j["out"] = os.path.join(outdir, f"{j['kind']}_{j['id']}.png")
    with open(out_f, "w") as f:
        for j in out:
            f.write(json.dumps(j) + "\n")
    print(f"{len(out)} jobs for {len(caps)} captions")


def pairs(man_f, cap_f, jobs_f, out_f):
    files = {m["id"]: m["file"] for m in load(man_f)}
    js = [j for j in load(jobs_f) if os.path.exists(j["out"])]
    out = [{"id": j["id"], "kind": j["kind"], "orig": files[j["id"]], "gen": j["out"], "change": j.get("change", "")} for j in js]
    t2i = [j for j in js if j["kind"] == "t2i"]
    if len(t2i) > 1:   # control: each photo against another photo's t2i image (a derangement), = what "unrelated" scores
        rng = random.Random(7)
        perm = list(range(len(t2i)))
        while any(i == p for i, p in enumerate(perm)):
            rng.shuffle(perm)
        out += [{"id": t2i[i]["id"], "kind": "shuffled", "orig": files[t2i[i]["id"]], "gen": t2i[p]["out"], "change": ""} for i, p in enumerate(perm)]
        # forced choice: the photo, then its own t2i image and another photo's, in a random order; chance = 50%
        out += [{"id": t2i[i]["id"], "kind": "pick", "orig": files[t2i[i]["id"]], "gen": t2i[i]["out"], "alt": t2i[p]["out"],
                 "right": 1 if rng.random() < 0.5 else 2, "change": ""} for i, p in enumerate(perm)]
    with open(out_f, "w") as f:
        for p in out:
            f.write(json.dumps(p) + "\n")
    print(f"{len(out)} judge items ({len(js)} pairs, {len(out) - len(js)} shuffled controls + forced choices)")


def report(man_f, cap_f, jobs_f, judged_f, sdlog, outdir):
    man, caps = load(man_f), {c["id"]: c for c in load(cap_f)}
    js, jd = load(jobs_f), load(judged_f)
    lines = [f"photos {len(man)}, captions {sum(1 for c in caps.values() if c.get('caption'))}, "
             f"edited captions {sum(1 for c in caps.values() if c.get('edit_prompt'))}, image jobs {len(js)}, "
             f"images made {sum(1 for j in js if os.path.exists(j['out']))}"]
    t1 = [c["t1"] for c in caps.values() if c.get("t1", {}).get("timings")]
    if t1:
        med = lambda xs: statistics.median(xs) if xs else 0   # noqa: E731
        lines.append("9B caption: prompt %.0f tok, prompt time %.1f s, gen %.1f tok/s (medians)" % (
            med([t["usage"]["prompt_tokens"] for t in t1 if t.get("usage")]),
            med([t["timings"].get("prompt_ms", 0) for t in t1]) / 1000, med([t["timings"].get("predicted_per_second", 0) for t in t1])))
    walls = [c["t1"]["wall_s"] for c in caps.values() if c.get("t1")]
    if walls:
        lines.append(f"9B caption wall per photo (encode + prompt + answer): median {statistics.median(walls):.1f} s")
    try:
        log = open(sdlog, errors="replace").read()
        samp = [float(x) for x in re.findall(r"sample completed in ([\d.]+) s", log)]
        enc = [float(x) for x in re.findall(r"encode_prompt completed in ([\d.]+) s", log)]
        dec = [float(x) for x in re.findall(r"vae_decode completed in ([\d.]+) s", log)]
        tot = re.findall(r"DGL execution completed in ([\d.]+) s", log)
        if samp:
            lines.append(f"Z-Image sampling per image: median {statistics.median(samp):.1f} s (min {min(samp):.1f}, max {max(samp):.1f}); "
                         f"text encode median {statistics.median(enc) if enc else 0:.1f} s; VAE decode median {statistics.median(dec) if dec else 0:.1f} s; "
                         f"whole batch {tot[-1] if tot else '?'} s")
    except FileNotFoundError:
        pass
    lines.append("")
    lines.append("9B judge, 0-10 'how closely does the generated image match the photo' (shuffled = a different photo's image):")
    for kind in ("t2i", "i2i", "edit", "shuffled"):
        s = [r["score"] for r in jd if r["kind"] == kind and r.get("score") is not None]
        if s:
            lines.append(f"  {kind:8s} n={len(s):3d}  mean {statistics.mean(s):.2f}  median {statistics.median(s):.1f}  min {min(s):.0f}  max {max(s):.0f}")
    pk = [r for r in jd if r["kind"] == "pick" and r.get("picked") in (1, 2)]
    if pk:
        lines.append(f"  forced choice (which of two caption-only images came from this photo; chance 50%): "
                     f"{sum(r['picked'] == r['right'] for r in pk)}/{len(pk)} right"
                     f"{'' if len(pk) == sum(r['kind'] == 'pick' for r in jd) else ', unparsed replies: ' + str(sum(r['kind'] == 'pick' for r in jd) - len(pk))}")
    ch = [r for r in jd if r["kind"] == "edit" and "change_ok" in r]
    if ch:
        lines.append(f"  edit: 9B says the asked change is visible in {sum(r['change_ok'] for r in ch)}/{len(ch)}")
    bad = [r for r in jd if r.get("error") or (r["kind"] != "pick" and r.get("score") is None)]
    if bad:
        lines.append(f"  judge replies without a score / errors: {len(bad)}")
    open(os.path.join(outdir, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # contact sheet: local file only (the photos must not be published; see fetch_unsplash.py)
    by = {(r["id"], r["kind"]): r for r in jd}
    rows = []
    for m in man:
        c = caps.get(m["id"], {})
        cells = [f'<td><img src="file://{html.escape(m["file"])}"><br><small>photo: {html.escape(m["photographer"])} / Unsplash</small></td>']
        for kind in ("t2i", "i2i", "edit"):
            j = next((j for j in js if j["id"] == m["id"] and j["kind"] == kind), None)
            r = by.get((m["id"], kind), {})
            if j and os.path.exists(j["out"]):
                note = f'{kind} score {r.get("score")}' + (f', change "{html.escape(j.get("change", ""))}" seen: {r.get("change_ok")}' if kind == "edit" else "")
                cells.append(f'<td><img src="{html.escape(os.path.relpath(j["out"], outdir))}"><br><small>{note}</small></td>')
            else:
                cells.append("<td>-</td>")
        rows.append("<tr>" + "".join(cells) + f'</tr><tr><td colspan="4"><small><b>caption:</b> {html.escape(c.get("caption", ""))}'
                    f'<br><b>edit:</b> {html.escape(c.get("edit_prompt", ""))}</small></td></tr>')
    open(os.path.join(outdir, "sheet.html"), "w").write(
        "<!doctype html><meta charset=utf-8><title>image to text to image</title><style>img{max-width:300px}td{vertical-align:top}</style>"
        "<p>Local review only: the photos are from the Unsplash Lite dataset, whose terms forbid publishing them.</p>"
        "<table><tr><th>photo</th><th>caption only</th><th>caption + photo</th><th>edited caption + photo</th></tr>" + "".join(rows) + "</table>")


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "jobs":
        import argparse
        ap = argparse.ArgumentParser()
        for n in ("man", "cap", "outdir", "out"):
            ap.add_argument(n)
        ap.add_argument("--area", type=int, default=512)
        ap.add_argument("--i2i", type=float, default=0.6)
        ap.add_argument("--edit", type=float, default=0.95)
        a = ap.parse_args(args)
        jobs(a.man, a.cap, a.outdir, a.out, a.area, a.i2i, a.edit)
    elif cmd == "pairs":
        pairs(*args)
    elif cmd == "report":
        report(*args)
    else:
        sys.exit("jobs | pairs | report")
