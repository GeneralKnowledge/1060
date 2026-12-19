"""Static site renderer. Public-safe by construction: the original article is
shown only as short excerpts (G8) with a link; revisions are append-only."""
import html, json, os, re
from pathlib import Path

from . import gates
from .research import load_doc
from .util import ROOT, norm, now, read_json, write_json

SITE = Path(os.environ.get("BBW_SITE", ROOT / "site"))
NAME = os.environ.get("BBW_NAME", "BBW")
EXPANSION = os.environ.get("BBW_EXPANSION", "the Bulletin Watchdog")
DISCLAIMER = ("An independent parody watchdog. Not affiliated with, endorsed by or connected to the BBC. "
              "We quote short excerpts for criticism and review and link to every original.")
SECTIONS = [("headline", "Headline Hygiene", "Does the headline say what the story says?"),
            ("evidence", "The Reality Check", "What independent evidence says about the facts."),
            ("attribution", "Source Control", "Who said what, and whose voice is missing."),
            ("context", "The Missing Bits", "Context that didn't make the cut."),
            ("language", "The Spin Cycle", "Words doing more work than they should."),
            ("framing", "Cast List", "Who gets cast as hero, villain or victim.")]
STATUS = {"published": ("CHECKED", "Analysis complete."),
          "uncertain": ("PARTLY CHECKED", "Some claims could not be settled with the evidence we could fetch. Read the findings marked Not Enough Info as open questions."),
          "disagreement": ("EVIDENCE DISAGREES", "Our evidence points in different directions on at least one claim. We show the disagreement instead of picking a winner."),
          "withheld": ("WITHHELD", "Our own checks failed, so we are not publishing a rewrite.")}

CSS = """
:root{--paper:#f6f1e7;--ink:#1d2a3a;--muted:#5d6b7a;--hi:#ffe45c;--ok:#2f7d5b;--bad:#b8501c;--warn:#8a6d00;--line:#d9cfbd}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:17px/1.55 Georgia,'Iowan Old Style',serif}
.wrap{max-width:980px;margin:0 auto;padding:0 20px}
header.mast{border-bottom:3px double var(--ink);padding:22px 0 10px}
.logo{font:italic 700 44px/1 Georgia,serif;letter-spacing:-1px}.logo .dog{font-style:normal}
.tag{font:13px/1.3 ui-monospace,Menlo,monospace;color:var(--muted);text-transform:uppercase;letter-spacing:.08em}
.disc{font:13px/1.4 ui-monospace,Menlo,monospace;background:#efe6d3;border:1px dashed var(--muted);padding:8px 12px;margin:12px 0}
nav a{margin-right:16px;font:14px ui-monospace,Menlo,monospace;color:var(--ink)}
h1{font-size:30px;line-height:1.2;margin:18px 0 6px}h2{font-size:22px;margin:34px 0 4px;border-bottom:1px solid var(--line)}
h2 small{display:block;font:italic 15px Georgia,serif;color:var(--muted);font-weight:normal}
.stamp{display:inline-block;transform:rotate(-3deg);border:3px solid currentColor;padding:2px 10px;font:700 14px ui-monospace,Menlo,monospace;letter-spacing:.12em}
.stamp.published{color:var(--ok)}.stamp.uncertain,.stamp.disagreement{color:var(--warn)}.stamp.withheld{color:var(--bad)}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:22px}@media(max-width:760px){.cols{grid-template-columns:1fr}}
.card{background:#fffdf8;border:1px solid var(--line);padding:14px 16px;margin:10px 0}
.lbl{font:12px ui-monospace,Menlo,monospace;text-transform:uppercase;letter-spacing:.08em;color:var(--muted)}
q,.ex{background:linear-gradient(transparent 55%,var(--hi) 55%)}q{quotes:'"' '"'}
.chip{font:11px ui-monospace,Menlo,monospace;border:1px solid var(--muted);border-radius:9px;padding:0 6px;margin-left:3px;color:var(--muted);text-decoration:none;white-space:nowrap}
.f{border-left:5px solid var(--bad)}.f.credit{border-left-color:var(--ok)}.f.minor{opacity:.95}
.meta{font:12px ui-monospace,Menlo,monospace;color:var(--muted)}
table{border-collapse:collapse;width:100%;font-size:15px}td,th{border-bottom:1px solid var(--line);padding:6px;text-align:left;vertical-align:top}
footer{margin:50px 0 30px;font:12px ui-monospace,Menlo,monospace;color:var(--muted);border-top:1px solid var(--line);padding-top:10px}
details summary{cursor:pointer}
"""


def e(s):
    return html.escape(str(s or ""))


def page(title, body, depth=0):
    up = "../" * depth
    return f"""<!DOCTYPE html><html lang="en-GB"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(title)}</title><style>{CSS}</style></head>
<body><div class="wrap"><header class="mast"><div class="logo"><span class="dog">&#x1F415;&#xFE0E;</span> {e(NAME)}</div>
<div class="tag">{e(NAME)}: {e(EXPANSION)} &middot; Same news. Less nonsense. Allegedly.</div>
<div class="disc">{e(DISCLAIMER)}</div>
<nav><a href="{up}index.html">Latest</a><a href="{up}method.html">How we check</a><a href="{up}own-goals.html">Our own goals</a><a href="{up}fairness.html">Are we just bashing the BBC?</a></nav></header>
{body}<footer>{e(NAME)} is an automated analysis system. Findings are machine-generated and checked by mechanical gates and a skeptic agent; they can be wrong, and when they are we log it on <a href="{up}own-goals.html">Our own goals</a>. Generated {now()}.</footer></div></body></html>"""


def _clip(text, n):
    w = norm(text).split()
    return " ".join(w[:n]) + (" …" if len(w) > n else "")


def _ev_chips(items, evmap):
    out = []
    for it in items or []:
        d = it.get("doc") if isinstance(it, dict) else it
        if d in evmap:
            out.append(f'<a class="chip" href="#{e(d)}">{e(d)}</a>')
    return "".join(out)


def render_story(st, meta, rev, prev=None):
    doc, findings = st["doc"], st.get("findings", [])
    status = st.get("status", "withheld")
    rc = st.get("rewrite_checked") or {}
    evmap = {}
    for it in st.get("evidence", []) + [x for f in findings for x in f.get("evidence", [])]:
        evmap.setdefault(it["doc"], None)
    for eid in list(evmap):
        try:
            evmap[eid] = load_doc(eid)[0]
        except Exception:
            evmap.pop(eid)
    # G8 excerpt budget: problems first, clip to keep within 10% of the article
    total = sum(len(s["text"].split()) for s in doc["sentences"]) or 1
    budget, clip = int(total * gates.MAX_SHARE), gates.MAX_QUOTE_WORDS
    order = sorted(findings, key=lambda f: (f.get("polarity") == "credit", f.get("severity") != "significant"))
    shown = {}
    for f in order:
        n = min(clip, len((f.get("excerpt") or "").split()), max(budget, 0))
        if n >= 3:
            shown[f["id"]] = _clip(f["excerpt"], n)
            budget -= n
    stamp, stamp_note = STATUS[status]
    b = [f'<p class="meta">Story {e(st["story_id"])} &middot; BBW revision {rev} &middot; analysed BBC version {st.get("version")} '
         f'&middot; <span class="stamp {status}">{stamp}</span></p>',
         f'<p class="meta">{e(stamp_note)}</p>']
    # BBC vs BBW
    hl_bbw = (rc.get("headline") or {}).get("text")
    b.append('<div class="cols"><div class="card"><div class="lbl">The BBC version</div>'
             f'<h1>{e(doc["headline"]["text"])}</h1><p><a href="{e(meta["url"])}">Read the original on the BBC website</a></p>'
             f'<p class="meta">First archived {e(meta["versions"][0]["fetched_at"])}; {len(meta["versions"])} version(s) seen; '
             f'source: {e(meta["versions"][-1]["source"])}</p></div>'
             '<div class="card"><div class="lbl">The BBW version</div>' +
             (f'<h1>{e(hl_bbw)}</h1>' if hl_bbw else '<h1>(withheld)</h1>') +
             "".join(f'<p>{e(s["text"])} ' + "".join(f'<span class="chip">{e(x)}</span>' for x in s.get("from", [])) + '</p>'
                     for s in rc.get("sentences", [])) +
             (('<p class="lbl">Still unknown</p><ul>' + "".join(f"<li>{e(u)}</li>" for u in rc.get("uncertain", [])) + "</ul>")
              if rc.get("uncertain") else "") + '</div></div>')
    # changes
    if rc.get("changes"):
        b.append('<h2>What we changed and why</h2><table><tr><th>BBC wording</th><th>BBW wording</th><th>Why</th></tr>' +
                 "".join(f'<tr><td><q>{e(_clip(c.get("original"), 20))}</q></td><td>{e(c.get("bbw"))}</td>'
                         f'<td>{e(c.get("why"))} <span class="chip">{e(c.get("finding"))}</span></td></tr>' for c in rc["changes"]) +
                 '</table>')
    # sections
    for key, title, sub in SECTIONS:
        fs = [f for f in findings if f.get("assessment") == key]
        if not fs:
            continue
        b.append(f"<h2>{e(title)}<small>{e(sub)}</small></h2>")
        for f in fs:
            cls = "credit" if f.get("polarity") == "credit" else f.get("severity", "")
            ex = shown.get(f["id"])
            sk = f.get("skeptic") or {}
            b.append(f'<div class="card f {cls}"><div class="lbl">{"Fair cop: the BBC got this right" if cls == "credit" else e(f.get("severity"))}'
                     f' &middot; confidence {e(f.get("confidence"))}{" &middot; " + e(f.get("label")) if f.get("label") else ""} &middot; {e(f["id"])}</div>'
                     + (f'<p><q>{e(ex)}</q></p>' if ex else "") + f'<p>{e(f.get("finding"))}</p>'
                     + (f'<p><b>Plainer:</b> {e(f["suggested"])}</p>' if f.get("suggested") else "")
                     + ("<p class='meta'>Evidence: " + _ev_chips(f.get("evidence"), evmap) + "</p>" if f.get("evidence") else "")
                     + (f'<p class="meta">Still uncertain: {e(f["uncertain"])}</p>' if f.get("uncertain") else "")
                     + (f'<details><summary class="meta">Skeptic: {e(sk.get("verdict"))}</summary><p>{e(sk.get("argument"))}</p></details>' if sk else "")
                     + '</div>')
    if not findings:
        b.append("<h2>Nothing to fix<small>Our agents found no problems they could support with evidence.</small></h2>")
    if st.get("overruled"):
        b.append('<h2>The Skeptic objected<small>Findings our own Skeptic agent overturned. We show them so you can judge.</small></h2>')
        for f in st["overruled"]:
            b.append(f'<div class="card"><div class="lbl">dropped &middot; {e(f.get("assessment"))}</div><p><s>{e(f.get("finding"))}</s></p>'
                     f'<p><b>Skeptic:</b> {e((f.get("skeptic") or {}).get("argument"))}</p></div>')
    # measurements
    c = doc["counts"]
    labels = {}
    for f in findings:
        if f.get("assessment") == "evidence" and f.get("label"):
            labels[f["label"]] = labels.get(f["label"], 0) + 1
    types = {}
    for cl in st.get("claims", []):
        types[cl.get("type")] = types.get(cl.get("type"), 0) + 1
    b.append('<h2>Measurements<small>Counts with exact definitions. We do not combine them into a score.</small></h2><table>' +
             f'<tr><td>Sentences / with quotations / with attribution</td><td>{c["sentences"]} / {c["with_quotes"]} / {c["attributed"]}</td></tr>'
             f'<tr><td>Sentences with numbers but no attribution</td><td>{c["unattributed_with_numbers"]}</td></tr>'
             f'<tr><td>Loaded-lexicon hits (hints, not verdicts)</td><td>{c["loaded_hits"]}</td></tr>'
             f'<tr><td>Speculative sentences (could, may, expected to...)</td><td>{c["speculative"]}</td></tr>'
             f'<tr><td>Claims by type</td><td>{e(", ".join(f"{k} {v}" for k, v in sorted(types.items())))}</td></tr>'
             f'<tr><td>Fact checks by result</td><td>{e(", ".join(f"{k} {v}" for k, v in sorted(labels.items())) or "none")}</td></tr>'
             f'<tr><td>Findings: problems / credits / overturned by Skeptic</td><td>{sum(f.get("polarity") != "credit" for f in findings)} / '
             f'{sum(f.get("polarity") == "credit" for f in findings)} / {len(st.get("overruled", []))}</td></tr></table>')
    # evidence
    if evmap:
        b.append('<h2>Evidence locker<small>Every document our agents cited, fetched by us, with time and fingerprint.</small></h2><table>')
        for eid, m in evmap.items():
            b.append(f'<tr id="{e(eid)}"><td>{e(eid)}</td><td><a href="{e(m["url"])}">{e(m["title"])}</a><br><span class="meta">{e(m["kind"])} &middot; fetched {e(m["fetched_at"])} &middot; sha256 {e(m["sha256"][:16])}</span></td></tr>')
        b.append('</table>')
    # audit trail
    rej = st.get("rejected", []) + [{"gate": ";".join(r["reasons"]), "item": r["sentence"]} for r in st.get("rewrite_rejected", [])]
    models = sorted({x.get("backend", "?") for x in st.get("calls", [])})
    b.append('<h2>Audit trail<small>What each agent did, and what our gates threw out.</small></h2>'
             f'<p class="meta">Models: {e(", ".join(models))}</p><table>' +
             "".join(f'<tr><td class="meta">{e(x["t"])}</td><td>{e(x["agent"])}</td><td>{e(x["msg"])}</td></tr>' for x in st.get("log", [])) +
             '</table>' + (f'<details><summary class="meta">{len(rej)} items rejected by gates</summary><ul>' +
                           "".join(f'<li class="meta">{e(r["gate"])}: {e(_clip(json.dumps(r["item"], ensure_ascii=False), 40))}</li>' for r in rej) +
                           '</ul></details>' if rej else ""))
    if prev:
        b.append(f'<p class="meta">Previous revision: <a href="r{rev - 1}.html">r{rev - 1}</a>. Why this revision: {e(prev)}</p>')
    return page(f"{NAME}: {doc['headline']['text']}", "\n".join(b), depth=2)


def publish(conn, st, reason="first analysis"):
    from .ingest import load
    from . import db
    meta, _, _ = load(st["story_id"], st["version"])
    sid = st["story_id"]
    rev = (conn.execute("SELECT MAX(rev) FROM publications WHERE story=?", (sid,)).fetchone()[0] or 0) + 1
    d = SITE / "s" / sid
    d.mkdir(parents=True, exist_ok=True)
    htmltext = render_story(st, meta, rev, prev=reason if rev > 1 else None)
    (d / f"r{rev}.html").write_text(htmltext)
    (d / "index.html").write_text(htmltext)
    write_json(d / f"r{rev}.json", {k: st.get(k) for k in ("story_id", "version", "status", "findings", "overruled",
                                                         "rewrite_checked", "claims", "log", "calls", "rejected",
                                                         "rewrite_rejected", "withheld_reasons", "coverage")})
    conn.execute("INSERT INTO publications VALUES(?,?,?,?,?,?,?)",
                 (sid, rev, now(), st["version"], st["status"], str(d / f"r{rev}.html"), reason))
    conn.commit()
    db.event(conn, sid, "published", f"r{rev} {st['status']}: {reason}")
    if rev > 1:
        old = read_json(d / f"r{rev - 1}.json")
        _own_goal(sid, rev, old, st, reason)
    from .export import article_json, write_article
    revs = [{"rev": r["rev"], "t": r["t"], "status": r["status"], "reason": r["reason"]}
            for r in conn.execute("SELECT rev,t,status,reason FROM publications WHERE story=? ORDER BY rev", (sid,))]
    write_article(SITE, article_json(st, rev, revs, demo=os.environ.get("BBW_DEMO") == "1"))
    render_index(conn)
    return rev


def _own_goal(sid, rev, old, new, reason):
    """Record how our own analysis changed. Nothing is overwritten."""
    of = {f.get("finding"): f for f in old.get("findings", [])}
    nf = {f.get("finding"): f for f in new.get("findings", [])}
    rec = {"t": now(), "story": sid, "rev": rev, "reason": reason,
           "status": [old.get("status"), new.get("status")],
           "dropped": [f for k, f in of.items() if k not in nf],
           "added": [f for k, f in nf.items() if k not in of]}
    for p in (SITE / "own-goals.json", SITE / "api" / "own-goals.json"):
        log = read_json(p) if p.exists() else []
        write_json(p, log + [{**rec, "dropped": [x.get("finding") for x in rec["dropped"]],
                              "added": [x.get("finding") for x in rec["added"]]} if "api" in str(p) else rec])


def render_index(conn):
    rows = conn.execute("""SELECT p.story, MAX(p.rev) rev, p.status, p.t, s.title FROM publications p
                           JOIN stories s ON s.id=p.story GROUP BY p.story ORDER BY p.t DESC""").fetchall()
    items = "".join(f'<div class="card"><span class="stamp {e(r["status"])}">{e(STATUS[r["status"]][0])}</span> '
                    f'<a href="s/{e(r["story"])}/index.html"><b>{e(r["title"])}</b></a>'
                    f'<p class="meta">revision {r["rev"]} &middot; {e(r["t"])}</p></div>' for r in rows)
    (SITE).mkdir(parents=True, exist_ok=True)
    (SITE / "index.html").write_text(page(f"{NAME}: latest", "<h1>Latest checks</h1>" + (items or "<p>Nothing yet.</p>")))
    # own goals
    p = SITE / "own-goals.json"
    log = read_json(p) if p.exists() else []
    og = "".join(f'<div class="card"><p class="meta">{e(x["t"])} &middot; <a href="s/{e(x["story"])}/r{x["rev"]}.html">{e(x["story"])} r{x["rev"]}</a></p>'
                 f'<p>Why: {e(x["reason"])}. Status {e(x["status"][0])} &rarr; {e(x["status"][1])}.</p>'
                 + "".join(f'<p>Withdrawn: <s>{e(f.get("finding"))}</s></p>' for f in x["dropped"])
                 + "".join(f'<p>New: {e(f.get("finding"))}</p>' for f in x["added"]) + '</div>' for x in reversed(log))
    (SITE / "own-goals.html").write_text(page(f"{NAME}: our own goals",
        "<h1>Our own goals</h1><p>Every time BBW changes its mind, the old analysis stays online and the change is logged here. "
        "No silent edits.</p>" + (og or "<p>No revisions yet.</p>")))
    render_fairness(conn)
    method = (ROOT / "docs" / "METHOD.md").read_text()
    (SITE / "method.html").write_text(page(f"{NAME}: how we check", f"<pre style='white-space:pre-wrap;font:15px/1.5 Georgia,serif'>{e(method)}</pre>"))


def render_fairness(conn):
    probs = credits = over = n = 0
    for r in conn.execute("SELECT path FROM publications"):
        j = Path(r["path"]).with_suffix(".json")
        if not j.exists():
            continue
        x = read_json(j)
        n += 1
        probs += sum(f.get("polarity") != "credit" for f in x.get("findings", []))
        credits += sum(f.get("polarity") == "credit" for f in x.get("findings", []))
        over += len(x.get("overruled", []))
    body = (f"<h1>Are we just bashing the BBC?</h1><p>An auditor that only ever finds fault is broken. These counts cover "
            f"every BBW revision ever published ({n}).</p><table>"
            f"<tr><td>Problems found</td><td>{probs}</td></tr><tr><td>Credits (the BBC got it right)</td><td>{credits}</td></tr>"
            f"<tr><td>Our findings overturned by our own Skeptic</td><td>{over}</td></tr></table>"
            "<p class='meta'>If credits stay near zero while the Skeptic rarely overturns anything, treat our findings with suspicion.</p>")
    (SITE / "fairness.html").write_text(page(f"{NAME}: fairness", body))
