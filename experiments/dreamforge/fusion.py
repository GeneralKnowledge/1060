#!/usr/bin/env python3
"""DreamForge: fuse two or three images into a new picture. Bonsai-9B makes the creative decisions, Z-Image draws.

A project is a directory that keeps everything (sources, analyses, concepts, briefs, prompts, images, critiques)
plus history.jsonl, so any round can be inspected, edited or branched from. Bonsai stages talk to serve.py --mmproj
(or any OpenAI-style server with image input and json_schema); drawing is a separate step (jobs.jsonl for
../i2t2i/make_dgl.py) so the 9B and the image model never share the GPU.

Stages (each works on many projects at once, so one GPU phase serves a whole batch):

  new      PROJECT --image A.jpg --image B.jpg [--image C.jpg] [controls]     (no model)
  analyse  PORT PROJECT...   each source on its own, in its own chat: a structured visual description
  concepts PORT PROJECT...   three different fusion concepts (creative briefs), shaped by the controls
  choose   PORT PROJECT...   the user's --concept N from `new`, or "surprise me": Bonsai picks and says why
  prompt   PORT PROJECT...   the current round's brief -> an image-generator prompt
  jobs     PROJECT... --out JOBS.jsonl   three images per project for the current round
  critique PORT PROJECT...   each image judged against the CHOSEN brief (not the revised one, not "is it pretty")
  revise   PORT PROJECT...   from the critiques: diagnosis, best version, revised brief -> a new round
  branch   PROJECT --from rN [--variant K] --note "more garden, less galaxy"   (a new round from any earlier one;
           its brief is revised by the next `revise`-like call: run `prompt` after it)
  compare  PORT PROJECT...   blind: best image of round 1 vs best of the last round, which fits the chosen brief?
  control  PORT PROJECT...   each last-round image critiqued against another project's brief: the "unrelated" baseline

Controls (stored in project.json, all optional):
  --approach dream|transform|surreal|beauty   --imagination 0-1   --preserve 0-1
  --treatment rich|painterly|photo|ethereal   --avoid "text, watermark"   --concept 1|2|3 (default: surprise)
"""
import argparse
import base64
import json
import os
import random
import re
import sys
import time
import urllib.request
import zlib

LETTERS = "ABC"
APPROACH = {
    "dream": "Dream fusion: blend all sources into a completely new world that none of them shows. Be imaginative.",
    "transform": "World transformation: keep one source's basic composition and layout (name it in base_image) and "
                 "bring in the other sources' objects, atmosphere and visual language.",
    "surreal": "Surreal collision: combine things that should not naturally coexist (a castle growing out of a "
               "whale, a forest inside a clock) into one striking, believable image.",
    "beauty": "Beauty interpretation: take the strongest visual qualities of every source and create something "
              "harmonious, cinematic and aesthetically striking.",
}
TREATMENT = {
    "rich": "rich detail, crisp textures, high dynamic range",
    "painterly": "painterly and artistic, visible brushwork, like a fine-art painting",
    "photo": "photorealistic, natural camera optics, like a real photograph",
    "ethereal": "ethereal and atmospheric, soft glow, haze and luminous light",
}


def imagination_rule(x):
    if x < 0.34:
        return ("Stay faithful: combine the sources in plausible, physically sensible ways. Prefer arrangement and "
                "blending over transformation.")
    if x < 0.67:
        return ("Be inventive but grounded: at least one element of each source should change form or role, "
                "while the scene stays easy to read.")
    return ("Be unconventional: use visual metaphors and unexpected transformations (one thing becoming another, "
            "impossible scale, inverted roles). Avoid the obvious 'A in front of B' combination.")


def preserve_rule(x):
    if x < 0.34:
        return "Transform freely: the sources are inspiration; their exact objects may disappear if the idea is stronger."
    if x < 0.67:
        return "Keep two or three recognisable details from each source; everything else may change."
    return "Keep the sources recognisable: their main subjects and most distinctive details must stay visible."


# ---------------------------------------------------------------- schemas (serve.py's JSON subset: no maxItems)
S = lambda n: {"type": "string", "maxLength": n}   # noqa: E731
L = lambda n: {"type": "array", "items": S(n)}      # noqa: E731
ANALYSIS = {"type": "object", "properties": {
    "main_subject": S(120), "secondary_objects": L(60), "environment": S(160), "composition": S(160),
    "colours": S(120), "textures": S(120), "lighting": S(120), "mood": S(80), "style": S(80),
    "distinctive_details": L(80), "what_makes_it_interesting": S(200)},
    "required": ["main_subject", "secondary_objects", "environment", "composition", "colours", "textures",
                 "lighting", "mood", "style", "distinctive_details", "what_makes_it_interesting"]}


def brief_schema(n):
    props = {"title": S(60), "concept": S(240), "primary_subject": S(120)}
    for k in range(n):
        props[f"borrowed_from_{LETTERS[k].lower()}"] = L(60)
    props.update({"transformations": L(100), "composition": S(160), "palette": S(120), "lighting": S(120),
                  "mood": S(80), "treatment": S(120), "base_image": {"enum": ["none"] + list(LETTERS[:n])},
                  "avoid": L(60)})
    return {"type": "object", "properties": props, "required": list(props)}


CHOICE = {"type": "object", "properties": {"choice": {"enum": ["1", "2", "3"]}, "reason": S(240)},
          "required": ["choice", "reason"]}
PROMPT = {"type": "object", "properties": {"prompt": S(900)}, "required": ["prompt"]}


def critique_schema(n):
    props = {f"seen_from_{LETTERS[k].lower()}": L(60) for k in range(n)}
    props.update({"missing": L(80), "transformations_visible": L(100), "unity": {"type": "integer"},
                  "brief_match": {"type": "integer"}, "avoid_violations": L(60), "main_problem": S(200)})
    return {"type": "object", "properties": props, "required": list(props)}


def revise_schema(n):
    return {"type": "object", "properties": {"diagnosis": L(160), "best_version": {"enum": ["1", "2", "3"]},
                                             "revised_brief": brief_schema(n)},
            "required": ["diagnosis", "best_version", "revised_brief"]}


PICK = {"type": "object", "properties": {"better": {"enum": ["1", "2", "same"]}, "reason": S(200)},
        "required": ["better", "reason"]}


# ---------------------------------------------------------------- plumbing
def img(path):
    ext = os.path.splitext(path)[1].lower()
    mime = "image/png" if ext == ".png" else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + base64.b64encode(open(path, "rb").read()).decode()}}


def txt(s):
    return {"type": "text", "text": s}


def chat(port, content, schema, max_tokens, temperature=0.0, seed=1):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens, "temperature": temperature,
            "seed": seed, "top_p": 0.95, "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}}
    t = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=1800))
    text = (r["choices"][0]["message"].get("content") or "").strip()
    meta = {"wall_s": round(time.time() - t, 2), "usage": r.get("usage"), "finish": r["choices"][0].get("finish_reason")}
    try:
        return trim(json.loads(text)), meta
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)   # stand-in servers may wrap it
        if m:
            try:
                return trim(json.loads(m.group(0))), meta
            except json.JSONDecodeError:
                pass
        raise ValueError(f"not JSON ({meta['finish']}): {text[:200]!r}")


def trim(x, most=6):
    """Lists capped at `most` items, duplicates dropped (the JSON guard has no maxItems; a small model may loop)."""
    if isinstance(x, dict):
        return {k: trim(v, most) for k, v in x.items()}
    if isinstance(x, list):
        seen, out = set(), []
        for v in x:
            key = json.dumps(v, sort_keys=True)
            if key not in seen:
                seen.add(key)
                out.append(trim(v, most))
        return out[:most]
    return x


class Project:
    def __init__(self, d):
        self.d = d
        self.p = json.load(open(os.path.join(d, "project.json")))

    @property
    def n(self):
        return len(self.p["sources"])

    def path(self, *a):
        return os.path.join(self.d, *a)

    def save(self):
        json.dump(self.p, open(self.path("project.json"), "w"), indent=1)

    def put(self, name, obj):
        json.dump(obj, open(self.path(name), "w"), indent=1)

    def get(self, name, default=None):
        try:
            return json.load(open(self.path(name)))
        except FileNotFoundError:
            return default

    def log(self, stage, **kw):
        with open(self.path("history.jsonl"), "a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stage": stage, **kw}) + "\n")

    @property
    def round(self):
        return self.p.get("round", 0)

    def rdir(self, r=None):
        d = self.path("rounds", f"r{r or self.round}")
        os.makedirs(d, exist_ok=True)
        return d


def each(projects, fn):
    ok = 0
    for d in projects:
        pr = Project(d)
        try:
            fn(pr)
            ok += 1
        except Exception as e:   # noqa: BLE001  (one bad project must not stop a batch)
            print(f"{d}: {type(e).__name__}: {e}", file=sys.stderr)
            pr.log("error", error=str(e)[:300])
    print(f"{ok}/{len(projects)} projects ok")
    return ok


def brief_text(b):
    return json.dumps(b, indent=1)


def controls_text(c):
    lines = [APPROACH[c["approach"]], imagination_rule(c["imagination"]), preserve_rule(c["preserve"]),
             f"Visual treatment: {TREATMENT[c['treatment']]}."]
    if c.get("avoid"):
        lines.append(f"Must not appear: {c['avoid']}.")
    return "\n".join(lines)


# ---------------------------------------------------------------- stages
def st_new(a):
    os.makedirs(a.project, exist_ok=True)
    if not 2 <= len(a.image) <= 3:
        sys.exit("2 or 3 images")
    p = {"sources": [os.path.abspath(f) for f in a.image], "round": 0,
         "controls": {"approach": a.approach, "imagination": a.imagination, "preserve": a.preserve,
                      "treatment": a.treatment, "avoid": a.avoid, "concept": a.concept}}
    json.dump(p, open(os.path.join(a.project, "project.json"), "w"), indent=1)
    Project(a.project).log("new", **p)
    print(f"{a.project}: {len(a.image)} sources, {p['controls']}")


def st_analyse(port, pr):
    out = []
    for k, src in enumerate(pr.p["sources"]):   # one chat per image: the first must not colour the second
        an, meta = chat(port, [img(src), txt(
            "Study this image as a visual artist would. Describe its main subject, secondary objects, environment, "
            "composition, colours, textures, lighting, mood and style, the distinctive details worth keeping, and "
            "what makes it visually interesting. Be concrete and specific; lists have at most 6 items.")],
            ANALYSIS, 700)
        out.append(an)
        pr.log("analyse", source=LETTERS[k], meta=meta)
    pr.put("analyses.json", out)


def sources_text(pr):
    an = pr.get("analyses.json")
    return "\n\n".join(f"Image {LETTERS[k]}:\n{brief_text(x)}" for k, x in enumerate(an))


def st_concepts(port, pr):
    c = pr.p["controls"]
    concepts, temp = [], 0.4 + 0.6 * c["imagination"]
    for i in range(3):
        before = "".join(f"\n- {x['title']}: {x['concept']}" for x in concepts)
        instr = (f"You are the creative director of an image studio. Here are independent analyses of {pr.n} source "
                 f"images.\n\n{sources_text(pr)}\n\nInvent ONE fusion concept that turns them into a single new, "
                 f"coherent image that none of the sources contains. Do not just place one image behind the other "
                 f"or list both descriptions: decide which elements to preserve, transform, combine or discard, and "
                 f"how they become one scene.\n\n{controls_text(c)}\n\nWrite a creative brief. borrowed_from_* lists "
                 f"the concrete elements taken from each image (2-5 each), transformations says how they change "
                 f"(1-4), base_image is the image whose layout is kept, or none. Lists have at most 5 items."
                 + (f"\n\nIt must be clearly different from these concepts already proposed:{before}" if before else ""))
        b, meta = chat(port, [txt(instr)], brief_schema(pr.n), 900, temperature=temp, seed=100 + i)
        concepts.append(b)
        pr.log("concept", index=i + 1, title=b.get("title"), meta=meta)
    pr.put("concepts.json", concepts)


def st_choose(port, pr):
    concepts, want = pr.get("concepts.json"), pr.p["controls"].get("concept")
    if want:
        ch, why = int(want), "chosen by the user"
    else:
        listing = "\n\n".join(f"Concept {i + 1}:\n{brief_text(b)}" for i, b in enumerate(concepts))
        r, meta = chat(port, [txt(f"{sources_text(pr)}\n\nThree fusion concepts for these images:\n\n{listing}\n\n"
                                  "Surprise me: pick the concept that will make the most striking AND coherent single "
                                  "image, where both sources clearly contribute. Say why in one sentence.")], CHOICE, 120)
        ch, why = int(r["choice"]), r["reason"]
        pr.log("choose", meta=meta)
    pr.p["chosen"], pr.p["round"] = ch, 1
    pr.save()
    pr.put("chosen_brief.json", concepts[ch - 1])
    json.dump(concepts[ch - 1], open(os.path.join(pr.rdir(1), "brief.json"), "w"), indent=1)
    pr.log("chosen", concept=ch, reason=why)
    print(f"{pr.d}: concept {ch} ({concepts[ch - 1].get('title')}): {why}")


def st_prompt(port, pr):
    rd = pr.rdir()
    b = json.load(open(os.path.join(rd, "brief.json")))
    c = pr.p["controls"]
    r, meta = chat(port, [txt(
        f"Creative brief:\n{brief_text(b)}\n\nWrite the prompt for a text-to-image model (it reads long natural "
        "sentences well) that realises this brief as ONE coherent image. Describe what is seen, not the idea: the "
        "primary subject and how the borrowed elements appear in it, the transformations, composition and camera "
        f"viewpoint, palette, lighting, mood, and the treatment ({TREATMENT[c['treatment']]}). 60-120 words, no "
        "preamble, no lists. If the brief has a user_note, follow it." + (" End with: " + ", ".join(f"no {x}" for x in b.get("avoid", [])) + "." if b.get("avoid") else ""))],
        PROMPT, 400, temperature=0.2, seed=7)
    open(os.path.join(rd, "prompt.txt"), "w").write(r["prompt"])
    pr.log("prompt", round=pr.round, prompt=r["prompt"], meta=meta)


def size_for(path, area):
    try:   # the first source's aspect ratio, so composition transfer keeps its frame (needs PIL; else square)
        from PIL import Image
        w, h = Image.open(path).size
        asp = max(0.5, min(2.0, w / h))
    except Exception:   # noqa: BLE001
        asp = 1.0
    return max(256, round((area * area * asp) ** 0.5 / 64) * 64), max(256, round((area * area / asp) ** 0.5 / 64) * 64)


def st_jobs(projects, out, area, base_strength):
    jobs = []
    for d in projects:
        pr = Project(d)
        rd, r = pr.rdir(), pr.round
        if not os.path.exists(os.path.join(rd, "prompt.txt")):
            continue
        b = json.load(open(os.path.join(rd, "brief.json")))
        prompt = open(os.path.join(rd, "prompt.txt")).read().strip()
        base = b.get("base_image", "none")
        init = pr.p["sources"][LETTERS.index(base)] if base in LETTERS[:pr.n] else ""
        w, h = size_for(init or pr.p["sources"][0], area)
        # strength from the preserve slider: keep more of the base layout when asked to preserve more
        strength = round(min(0.95, max(0.55, base_strength - 0.3 * pr.p["controls"]["preserve"])), 2)
        prev_best = pr.p.get("best_image")   # set by revise: one of the three refines the previous round's best
        for v in (1, 2, 3):
            j = {"project": d, "round": r, "variant": v, "prompt": prompt, "width": w, "height": h,
                 "seed": 1000 * r + 10 * v + zlib.crc32(d.encode()) % 997, "init": "", "strength": 1.0,
                 "out": os.path.join(rd, f"v{v}.png")}
            if init and v != 3:
                j.update(init=init, strength=strength)
            if v == 3 and prev_best:
                j.update(init=prev_best, strength=0.7)
            jobs.append(j)
    with open(out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(f"{len(jobs)} image jobs -> {out}")


def critique(port, pr, image, brief, n):
    r, meta = chat(port, [img(image), txt(
        f"This image was generated to realise the creative brief below. Judge it ONLY against the brief, not on "
        f"whether you like it.\n\n{brief_text(brief)}\n\nList which borrowed elements you can actually see "
        "(seen_from_*), what from the brief is missing, which transformations are visible, whether anything from "
        "'avoid' appears, unity 0-10 (do the sources' ideas read as one coherent scene, or as separate pieces?), "
        "brief_match 0-10 (how fully the brief is realised), and the main problem in one sentence.")],
        critique_schema(n), 500)
    for k in ("unity", "brief_match"):
        r[k] = max(0, min(10, int(r.get(k) or 0)))
    return r, meta


def st_critique(port, pr):
    rd, chosen = pr.rdir(), pr.get("chosen_brief.json")
    out = {}
    for v in (1, 2, 3):
        f = os.path.join(rd, f"v{v}.png")
        if os.path.exists(f):
            out[str(v)], meta = critique(port, pr, f, chosen, pr.n)
            pr.log("critique", round=pr.round, variant=v, unity=out[str(v)]["unity"],
                   brief_match=out[str(v)]["brief_match"], meta=meta)
    json.dump(out, open(os.path.join(rd, "critique.json"), "w"), indent=1)


def st_revise(port, pr, note=""):
    rd, chosen = pr.rdir(), pr.get("chosen_brief.json")
    cur = json.load(open(os.path.join(rd, "brief.json")))
    crit = json.load(open(os.path.join(rd, "critique.json")))
    listing = "\n\n".join(f"Version {v}:\n{brief_text(c)}" for v, c in crit.items())
    r, meta = chat(port, [txt(
        f"The goal is this creative brief (the user's choice; do not change its concept):\n{brief_text(chosen)}\n\n"
        f"Round {pr.round} used this working brief:\n{brief_text(cur)}\n\nCritiques of the three images it produced:\n\n"
        f"{listing}\n\n" + (f"The user's note for the next round: {note}\n\n" if note else "")
        + "Diagnose what worked and what did not (e.g. 'too much of B, not enough of A', 'the sources look pasted "
        "together', 'colours too dark'), pick the best version, and write a revised working brief that fixes the "
        "problems while keeping the concept. Lists have at most 5 items.")], revise_schema(pr.n), 1100, temperature=0.2, seed=11)
    best = int(r["best_version"])
    old = pr.round
    pr.p["round"], pr.p["best_image"] = old + 1, os.path.join(rd, f"v{best}.png")
    pr.save()
    json.dump(r["revised_brief"], open(os.path.join(pr.rdir(), "brief.json"), "w"), indent=1)
    json.dump({"diagnosis": r["diagnosis"], "best_version": best, "note": note},
              open(os.path.join(rd, "revision.json"), "w"), indent=1)
    pr.log("revise", round=old, best=best, diagnosis=r["diagnosis"], meta=meta)


def st_branch(a):
    pr = Project(a.project)
    src = pr.path("rounds", a.frm)
    if not os.path.isdir(src):
        sys.exit(f"no round {a.frm}")
    new = max(int(x[1:]) for x in os.listdir(pr.path("rounds"))) + 1
    nd = pr.path("rounds", f"r{new}")
    os.makedirs(nd)
    b = json.load(open(os.path.join(src, "brief.json")))
    if a.note:
        b["user_note"] = a.note   # read by `prompt` through the brief
    json.dump(b, open(os.path.join(nd, "brief.json"), "w"), indent=1)
    pr.p["round"] = new
    pr.p["best_image"] = os.path.join(src, f"v{a.variant}.png") if a.variant else None
    pr.save()
    pr.log("branch", source=a.frm, round=new, variant=a.variant, note=a.note)
    print(f"{a.project}: r{new} from {a.frm}" + (f" v{a.variant}" if a.variant else ""))


def st_compare(port, pr):
    """Blind A/B against the chosen brief: the best image of round 1 vs the best of the last drawn round."""
    def best(r):
        c = json.load(open(pr.path("rounds", f"r{r}", "critique.json")))
        v = max(c, key=lambda k: (c[k]["brief_match"], c[k]["unity"]))
        return pr.path("rounds", f"r{r}", f"v{v}.png"), c[v]
    last = max(int(x[1:]) for x in os.listdir(pr.path("rounds")) if os.path.exists(pr.path("rounds", x, "critique.json")))
    if last == 1:
        return
    (f1, c1), (fl, cl) = best(1), best(last)
    flip = random.Random(pr.d).random() < 0.5
    one, two = (fl, f1) if flip else (f1, fl)
    r, meta = chat(port, [txt(f"Creative brief:\n{brief_text(pr.get('chosen_brief.json'))}\n\nImage 1:"), img(one),
                          txt("Image 2:"), img(two),
                          txt("Which image realises the brief better (all borrowed elements, the transformations, "
                              "one coherent scene)? Answer 1, 2 or same, and why in one sentence.")], PICK, 120)
    winner = {"1": "last" if flip else "r1", "2": "r1" if flip else "last", "same": "same"}[r["better"]]
    res = {"r1": f1, "last": fl, "last_round": last, "winner": winner, "reason": r["reason"],
           "scores": {"r1": [c1["brief_match"], c1["unity"]], "last": [cl["brief_match"], cl["unity"]]}}
    pr.put("compare.json", res)
    pr.log("compare", **res, meta=meta)


def st_control(port, projects):
    """Each project's last-round images critiqued against a different project's chosen brief (fixed derangement)."""
    if len(projects) < 2:
        return
    prs = [Project(d) for d in projects]
    for i, pr in enumerate(prs):
        other = prs[(i + 1) % len(prs)]
        if other.n != pr.n:
            continue
        rd = max((pr.path("rounds", x) for x in os.listdir(pr.path("rounds"))), key=lambda p: int(os.path.basename(p)[1:]))
        f = os.path.join(rd, "v1.png")
        if os.path.exists(f) and other.get("chosen_brief.json"):
            c, meta = critique(port, pr, f, other.get("chosen_brief.json"), pr.n)
            pr.put("control.json", {"image": f, "brief_of": other.d, **c})
            pr.log("control", brief_match=c["brief_match"], unity=c["unity"], meta=meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    n = sp.add_parser("new")
    n.add_argument("project")
    n.add_argument("--image", action="append", required=True)
    n.add_argument("--approach", choices=list(APPROACH), default="dream")
    n.add_argument("--imagination", type=float, default=0.75)
    n.add_argument("--preserve", type=float, default=0.45)
    n.add_argument("--treatment", choices=list(TREATMENT), default="rich")
    n.add_argument("--avoid", default="text, watermark")
    n.add_argument("--concept", type=int, choices=(1, 2, 3), default=None, help="default: surprise me")
    for name in ("analyse", "concepts", "choose", "prompt", "critique", "revise", "compare", "control"):
        s = sp.add_parser(name)
        s.add_argument("port")
        s.add_argument("projects", nargs="+")
        if name == "revise":
            s.add_argument("--note", default="")
    j = sp.add_parser("jobs")
    j.add_argument("projects", nargs="+")
    j.add_argument("--out", required=True)
    j.add_argument("--area", type=int, default=512)
    j.add_argument("--base-strength", type=float, default=0.95, help="img2img strength at preserve=0 (minus 0.3 x preserve)")
    b = sp.add_parser("branch")
    b.add_argument("project")
    b.add_argument("--from", dest="frm", required=True, help="round to branch from, e.g. r1")
    b.add_argument("--variant", type=int, choices=(1, 2, 3), default=None, help="refine this image of that round")
    b.add_argument("--note", default="", help="what to change, e.g. 'more garden, less galaxy'")
    a = ap.parse_args()
    if a.cmd == "new":
        return st_new(a)
    if a.cmd == "branch":
        return st_branch(a)
    if a.cmd == "jobs":
        return st_jobs(a.projects, a.out, a.area, a.base_strength)
    if a.cmd == "control":
        return st_control(a.port, a.projects)
    fn = {"analyse": st_analyse, "concepts": st_concepts, "choose": st_choose, "prompt": st_prompt,
          "critique": st_critique, "compare": st_compare,
          "revise": lambda port, pr: st_revise(port, pr, a.note)}[a.cmd]
    ok = each(a.projects, lambda pr: fn(a.port, pr))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
