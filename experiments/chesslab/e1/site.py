"""Generate the E1 results website (one static page, no external assets).

python3 e1/site.py --work DIR --out SITE_DIR
Reads DIR/results.jsonl (latest row per net+variant wins) and re-reads each match's
fastchess.log so the page always shows what the logs say.
"""

from __future__ import annotations

import argparse
import glob
import html
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import match as matchmod  # noqa: E402

DESC = {
    "K0": "Original Stockfish 18 net (reference)",
    "K1": "INT16: what Stockfish already stores; null test",
    "K2": "INT8 feature transformer, scale per neuron per 64 inputs",
    "K3": "INT4 feature transformer",
    "K4": "INT2 (4 levels) feature transformer",
    "Kt": "Ternary {-s, 0, +s} feature transformer",
    "Kb": "Binary {-s, +s} feature transformer",
    "M1": "Ternary FT + INT8 PSQT (1 MB budget candidate)",
    "K3s": "INT4 feature transformer, small groups (16 inputs per scale)",
    "U1": "Usage-tiered: INT8 for features covering 95% of activity, INT4 next, ternary for rare ones; INT8 PSQT",
    "U2": "Usage-tiered: INT8 for 90% of activity, INT4 next, rarest pruned; INT8 PSQT",
    "Q1": "Trained (distilled from the original): ternary feature transformer. Elo measured on the net before the fp16 round-trip fix: screening only, not evidence for the fixed net",
    "Q2": "Trained: INT8 for features covering 90% of activity, ternary for the rest; INT8 PSQT. Elo measured on the net before the fp16 round-trip fix: screening only, not evidence for the fixed net",
    "Q3": "Trained: INT8 for 80% of activity, ternary for the rest; INT8 PSQT. Elo measured on the net before the fp16 round-trip fix: screening only, not evidence for the fixed net",
    "Q4": "As Q2, trained longer on 477k game positions. Elo measured on the net before the fp16 round-trip fix: screening only, not evidence for the fixed net",
    "Q5": "Trained on game positions: INT8 for 95% of activity, ternary for the rest; INT8 PSQT. Elo measured on the net before the fp16 round-trip fix: screening only, not evidence for the fixed net",
}
NETS = {"small": "Small net (nn-37f18f62d772, 3.5 MB file)",
        "big": "Big net (nn-c288c895ea92, 109 MB file)"}
COLOR = {"small": ("#f47230", "#e76624"), "big": ("#257de0", "#338ced")}
FLOOR = -800   # Elo shown for "lost every game" (infinite in the Elo model)


def load(work: str) -> list[dict]:
    rows = {}
    path = os.path.join(work, "results.jsonl")
    if not os.path.exists(path):
        return []
    for line in open(path):
        r = json.loads(line)
        vdir = os.path.join(work, r["net"], r["variant"])
        logs = sorted(glob.glob(os.path.join(vdir, "match*", "fastchess.log")))
        parts = [matchmod.parse(open(f).read()) for f in logs]
        parts = [m for m in parts if "ptnml" in m]
        if parts:
            r["match"] = {**(r.get("match") or {}), **combine(parts)}
        rows[(r["net"], r["variant"])] = r
    return list(rows.values())


def combine(parts: list[dict]) -> dict:
    """Pool several matches (same pairing, different opening seeds) by pentanomial counts.
    Counts are from the reference's side; Elo is returned from the candidate's side."""
    p = [sum(m["ptnml"][i] for m in parts) for i in range(5)]
    n = sum(p)
    out = {"ptnml": p, "games": sum(m["games"] for m in parts), "wins": sum(m["wins"] for m in parts),
           "losses": sum(m["losses"] for m in parts), "draws": sum(m["draws"] for m in parts),
           "matches": len(parts)}
    v = [0, 0.25, 0.5, 0.75, 1.0]
    mu = sum(a * b for a, b in zip(p, v)) / n
    if mu <= 0 or mu >= 1:
        out["elo_b_vs_a"] = math.inf if mu <= 0 else -math.inf
        out["elo_err"] = math.nan
        return out
    var = sum(a * (b - mu) ** 2 for a, b in zip(p, v)) / n
    se = math.sqrt(var / n)
    elo = lambda s: -400 * math.log10(1 / min(max(s, 1e-9), 1 - 1e-9) - 1)
    out["elo_b_vs_a"] = -elo(mu)
    out["elo_err"] = (elo(mu + 1.96 * se) - elo(mu - 1.96 * se)) / 2
    return out


def fmt_bytes(b: float) -> str:
    return f"{b / 1e6:.2f} MB" if b >= 1e6 else f"{b / 1e3:.0f} KB"


def elo_cell(m: dict | None) -> tuple[str, float | None, float | None]:
    if not m or "elo_b_vs_a" not in m:
        return ("reference" if m is None else "pending"), None, None
    e, err = m["elo_b_vs_a"], m.get("elo_err")
    if math.isinf(e) or e <= FLOOR:
        return f"lost {m.get('losses', 0)}/{m.get('games', 0)}", FLOOR, None
    if err is None or math.isnan(err):
        err = 0.0
    return f"{e:+.0f} &plusmn; {err:.0f}", e, err


def chart(rows: list[dict]) -> str:
    """Packed size (log x) vs Elo against own original, error bars, 1 MB line."""
    W, H, L, R, T, B = 420, 340, 50, 12, 14, 42
    xs = [r["packed_xz_bytes"] for r in rows] + [1e6]
    lo, hi = math.log10(min(xs) * 0.7), math.log10(max(xs) * 1.4)
    ys_lo, ys_hi = FLOOR - 50, 50

    def X(b):
        return L + (math.log10(b) - lo) / (hi - lo) * (W - L - R)

    def Y(e):
        return T + (ys_hi - e) / (ys_hi - ys_lo) * (H - T - B)

    out = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Packed size versus Elo change" class="chart">']
    for e in range(0, FLOOR - 1, -200):
        out.append(f'<line class="grid" x1="{L}" x2="{W - R}" y1="{Y(e):.1f}" y2="{Y(e):.1f}"/>'
                   f'<text class="tick" x="{L - 6}" y="{Y(e) + 4:.1f}" text-anchor="end">{e:+d}</text>')
    for d in range(math.ceil(lo), math.floor(hi) + 1):
        for m in (1, 3):
            v = m * 10 ** d
            if lo <= math.log10(v) <= hi:
                out.append(f'<line class="grid" x1="{X(v):.1f}" x2="{X(v):.1f}" y1="{T}" y2="{H - B}"/>'
                           f'<text class="tick" x="{X(v):.1f}" y="{H - B + 16}" text-anchor="middle">{fmt_bytes(v)}</text>')
    out.append(f'<line class="mb" x1="{X(1e6):.1f}" x2="{X(1e6):.1f}" y1="{T}" y2="{H - B}"/>'
               f'<text class="mbl" x="{X(1e6) + 4:.1f}" y="{T + 12}">1 MB</text>')
    out.append(f'<line class="zero" x1="{L}" x2="{W - R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}"/>')
    out.append(f'<text class="axis" x="{(L + W - R) / 2}" y="{H - 6}" text-anchor="middle">'
               'size on disk, packed + xz (log scale)</text>')
    out.append(f'<text class="axis" transform="translate(14 {(T + H - B) / 2}) rotate(-90)" '
               'text-anchor="middle">Elo vs its own original</text>')
    placed: list[tuple[float, float]] = []
    for r in sorted(rows, key=lambda r: (r["net"], -r["packed_xz_bytes"])):
        txt, e, err = elo_cell(r.get("match"))
        if r["variant"] == "K0":
            e, err = 0.0, 0.0
        if e is None:
            continue
        x, y = X(r["packed_xz_bytes"]), Y(e)
        tip = html.escape(f'{r["net"]} {r["variant"]}: {fmt_bytes(r["packed_xz_bytes"])}, '
                          f'Elo {txt.replace("&plusmn;", "±")}')
        if err:
            out.append(f'<line class="err s-{r["net"]}" x1="{x:.1f}" x2="{x:.1f}" '
                       f'y1="{Y(max(e - err, ys_lo)):.1f}" y2="{Y(min(e + err, ys_hi)):.1f}"/>')
        hollow = " hollow" if e == FLOOR else ""
        lx, ly = x + 8, y - 7
        while any(abs(lx - px) < 26 and abs(ly - py) < 13 for px, py in placed):
            ly -= 14
        placed.append((lx, ly))
        out.append(f'<g class="pt" tabindex="0" data-tip="{tip}"><circle class="hit" cx="{x:.1f}" cy="{y:.1f}" r="14"/>'
                   f'<circle class="dot s-{r["net"]}{hollow}" cx="{x:.1f}" cy="{y:.1f}" r="5"/>'
                   f'<text class="lbl" x="{lx:.1f}" y="{ly:.1f}">{r["variant"]}</text></g>')
    out.append("</svg>")
    return "".join(out)


def table(rows: list[dict], net: str) -> str:
    rs = sorted([r for r in rows if r["net"] == net], key=lambda r: -r["packed_xz_bytes"])
    if not rs:
        return ""
    h = [f'<h3>{html.escape(NETS[net])}</h3><div class="scroll"><table><thead><tr>'
         '<th>Variant</th><th>Size (packed + xz)</th><th>Elo vs original</th><th>What</th><th>W / D / L</th>'
         '<th>Eval MAE (open / mid / end)</th><th>Eval corr.</th><th>Packed</th><th>Stockfish file</th><th>Speed</th>'
         '</tr></thead><tbody>']
    for r in rs:
        m = r.get("match") or {}
        txt, _, _ = elo_cell(m if r["variant"] != "K0" else None)
        ee = r["evalerr"]
        mae = " / ".join(f'{ee[p]["mae"]:.0f}' for p in ("opening", "middlegame", "endgame") if p in ee)
        wdl = f'{m.get("wins", "")} / {m.get("draws", "")} / {m.get("losses", "")}' if m.get("games") else ""
        # wins/losses in fastchess are from the reference's (K0's) side; flip for the candidate
        if m.get("games"):
            wdl = f'{m["losses"]} / {m["draws"]} / {m["wins"]}'
        nps = r["bench"].get("nps")
        h.append(f'<tr><td><b>{r["variant"]}</b></td><td><b>{fmt_bytes(r["packed_xz_bytes"])}</b></td><td>{txt}</td>'
                 f'<td>{html.escape(DESC.get(r["variant"], ""))}</td><td>{wdl}</td><td>{mae}</td>'
                 f'<td>{ee["all"]["pearson"]:.3f}</td><td>{fmt_bytes(r["packed_bytes"])}</td>'
                 f'<td>{fmt_bytes(r["sf_file_bytes"])}</td><td>{nps / 1e6:.2f} M nps</td></tr>')
    h.append("</tbody></table></div>")
    return "".join(h)


CSS = """
:root{--bg:#fbfaf7;--surface:#ffffff;--ink:#191919;--ink2:#666;--line:#e4e2dc;--grid:#efefef;
--s-small:%s;--s-big:%s;--accent:#1b64be}
@media (prefers-color-scheme:dark){:root{--bg:#121212;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;
--line:#333;--grid:#2a2a2a;--s-small:%s;--s-big:%s;--accent:#84b9f3}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:20px 16px 60px}
h1{font-size:1.6rem;line-height:1.2;margin:.2em 0}h2{font-size:1.2rem;margin-top:2em}
h3{font-size:1rem;margin:1.5em 0 .5em}.sub{color:var(--ink2);margin-top:0}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px;margin:12px 0}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px}
.tile .v{font-size:1.5rem;font-weight:650}.tile .k{color:var(--ink2);font-size:.85rem}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%%;font-size:.86rem;background:var(--surface)}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);white-space:nowrap}
td:nth-child(4){white-space:normal;min-width:200px}th{color:var(--ink2);font-weight:600}
.chart{width:100%%;height:auto;display:block}.grid{stroke:var(--grid);stroke-width:1}
.zero{stroke:var(--ink2);stroke-width:1}.mb{stroke:var(--accent);stroke-width:1.5;stroke-dasharray:4 4}
.mbl{fill:var(--accent);font-size:13px}.tick,.axis{fill:var(--ink2);font-size:12px}
.lbl{fill:var(--ink);font-size:13px;font-weight:600}.dot{stroke:var(--surface);stroke-width:2}
.s-small{fill:var(--s-small);stroke:var(--s-small)}.s-big{fill:var(--s-big);stroke:var(--s-big)}
circle.dot{stroke:var(--surface)}.hollow{fill:var(--surface)!important;stroke-width:2}
circle.dot.hollow.s-small{stroke:var(--s-small)}circle.dot.hollow.s-big{stroke:var(--s-big)}
.err{stroke-width:2;fill:none}.hit{fill:transparent}
.legend{display:flex;flex-wrap:wrap;gap:6px 16px;white-space:nowrap;font-size:.85rem;color:var(--ink2);margin:4px 0 8px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%%;margin-right:6px;vertical-align:-1px}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:.8rem;
padding:6px 8px;border-radius:6px;display:none;max-width:260px}
ul{padding-left:1.2em}li{margin:.3em 0}code{font-size:.85em}.muted{color:var(--ink2);font-size:.85rem}
"""

JS = """
const tip=document.getElementById('tip');
document.querySelectorAll('.pt').forEach(g=>{
 const show=e=>{tip.textContent=g.dataset.tip;tip.style.display='block';
  const r=g.getBoundingClientRect();tip.style.left=Math.min(r.left+10,innerWidth-270)+'px';
  tip.style.top=(r.top-36)+'px'};
 g.addEventListener('mouseenter',show);g.addEventListener('focus',show);g.addEventListener('click',show);
 g.addEventListener('mouseleave',()=>tip.style.display='none');g.addEventListener('blur',()=>tip.style.display='none');
});
"""


def confirm_section(path: str | None) -> str:
    """Reserved-seed confirmation (results/e1-confirm.json from e1/confirm_report.py): per seed and pooled."""
    if not path or not os.path.exists(path):
        return ""
    d = json.load(open(path))
    seeds = [str(s) for s in d["seeds"]]
    f = lambda m: f"{m['elo']:+.0f} ± {m['elo_err']:.0f}" if m else "…"
    rows = []
    for c in d["candidates"]:
        rows.append(f"<tr><td>{c['budget'] / 1e6:.2f} MB</td><td>{c['population']}</td><td>{c['bytes'] / 1e3:.0f} KB</td>"
                    f"<td>{f(c.get('prelim'))}</td>" + "".join(f"<td>{f(c['seeds'].get(s))}</td>" for s in seeds) +
                    f"<td><b>{f(c.get('pooled'))}</b></td><td>{c.get('prelim_rank', '')} → {c.get('confirm_rank', '')}</td></tr>")
    ver = "".join(f"<tr><td>{int(b) / 1e6:.2f} MB</td><td>{v.get('diff', 0):+.0f}</td><td>{v.get('threshold', 0):.0f}</td>"
                  f"<td>{', '.join(f'{x:+.0f}' for x in v.get('per_seed_diff', {}).values())}</td><td>{v['status']}</td></tr>"
                  for b, v in d["verdicts"].items())
    return f"""<h2>Confirmation on reserved seeds</h2>
<div class="card"><p>Each population's finalist per budget played 200 colour-reversed pairs on each of two seeds never used
for screening ({', '.join(seeds)}). Elo vs the original small net, 95% intervals; each pair is one sample (pentanomial).</p>
<div class="scroll"><table><thead><tr><th>Budget</th><th>Population</th><th>Size</th><th>Screening (seed 11)</th>
{''.join(f'<th>Seed {s}</th>' for s in seeds)}<th>Pooled</th><th>Rank screening → confirmed</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<h3>Predeclared comparison: sensitivity minus activity</h3>
<div class="scroll"><table><thead><tr><th>Budget</th><th>Pooled difference</th><th>Needed</th><th>Per seed</th><th>Verdict</th></tr></thead>
<tbody>{ver}</tbody></table></div>
<p class="muted">Confirmed = pooled difference larger than 1.96 combined standard errors and the same sign on both seeds.
Both populations met the same openings, so treating them as independent makes the test conservative.
{d.get('unique_nets', '')} distinct nets among {d.get('lab_candidates', '')} lab candidates; identical nets count once.</p></div>
"""


def lab_section(lab_db: str | None) -> str:
    """Funnel and finalists from the Parallel Compression Lab database (pcl/lab.py)."""
    if not lab_db or not os.path.exists(lab_db):
        return ""
    import sqlite3
    d = sqlite3.connect(lab_db)
    stages = ["static", "phase", "decision", "prelim", "confirm"]
    names = {"static": "Static error (search positions)", "phase": "Phase error (held-out positions)",
             "decision": "Decision test (1,119 positions)", "prelim": "Preliminary match (200 games)",
             "confirm": "Confirmation (800 games, reserved seeds)"}
    entered = {s: d.execute("select count(distinct cand) from jobs where stage=?", (s,)).fetchone()[0] for s in stages}
    done = {s: d.execute("select count(*) from results where stage=?", (s,)).fetchone()[0] for s in stages}
    funnel = "".join(f"<tr><td>{names[s]}</td><td>{entered[s]}</td><td>{done[s]}</td></tr>" for s in stages)
    rows = []
    q = ("select c.id, c.population, c.budget, c.bytes, c.status, c.note from candidates c "
         "where exists(select 1 from results r where r.cand=c.id and r.stage='decision') order by c.budget, c.population, c.id")
    for cid, pop, budget, b, status, note in d.execute(q).fetchall():
        res = {st: json.loads(m) for st, m in d.execute("select stage, metrics from results where cand=?", (cid,))}
        def elo(st):
            m = res.get(st)
            if not m:
                return "pending" if status in ("running", "queued") and st in ("prelim", "confirm") else ""
            return f"{m['elo']:+.0f} ± {m['elo_err']:.0f}" if m.get("elo_err") == m.get("elo_err") else f"{m['elo']}"
        rows.append(f"<tr><td>{fmt_bytes(budget)}</td><td>{html.escape(pop)}</td><td>{fmt_bytes(b)}</td>"
                    f"<td>{res['static']['mae']:.0f}</td><td>{res['phase']['phase_score']:.1f}</td>"
                    f"<td>{100 * res['decision']['agree']:.1f}%</td><td>{100 * res['decision']['agree_endgame']:.1f}%</td>"
                    f"<td>{elo('prelim')}</td><td>{elo('confirm')}</td><td>{html.escape(status)}</td></tr>")
    return f"""<h2>Parallel lab: the selection funnel</h2>
<div class="card"><p>Candidates from four populations (evolved by activity, evolved by decision sensitivity,
a sensitivity-informed hand layout, and distilled reference nets) pass the same funnel. Each stage keeps the best few
per size budget and population; only matches decide.</p>
<div class="scroll"><table><tr><th>Stage</th><th>Entered</th><th>Scored</th></tr>{funnel}</table></div></div>
<div class="card"><div class="scroll"><table><tr><th>Budget</th><th>Population</th><th>Size</th><th>Static MAE</th><th>Phase score</th>
<th>Same move</th><th>Endgame same move</th><th>Prelim Elo</th><th>Confirmed Elo</th><th>Status</th></tr>{''.join(rows)}</table></div>
<p class="muted">Phase score = mean over opening, middlegame and endgame of the eval error relative to plain INT8 (1.0 = as good as INT8).
Elo is against the uncompressed small net. Confirmation uses opening seeds no exploration stage may use.</p></div>
"""


def page(rows: list[dict], meta: dict) -> str:
    best = None
    for r in rows:
        if r["packed_xz_bytes"] <= 1e6 and r["variant"] != "K0":
            _, e, err = elo_cell(r.get("match"))
            if e is not None and (best is None or e > best[1]):
                best = (r, e, err)
    k0s = next((r for r in rows if r["net"] == "small" and r["variant"] == "K0"), None)
    k0b = next((r for r in rows if r["net"] == "big" and r["variant"] == "K0"), None)
    tiles = []
    if k0b:
        tiles.append(("Big net (original, packed + xz)", fmt_bytes(k0b["packed_xz_bytes"])))
    if k0s:
        tiles.append(("Small net (original, packed + xz)", fmt_bytes(k0s["packed_xz_bytes"])))
    if best:
        r, e, err = best
        tiles.append((f"Best under 1 MB ({r['net']} {r['variant']}, {fmt_bytes(r['packed_xz_bytes'])})",
                      "lost all games" if e == FLOOR else f"{e:+.0f} ± {err or 0:.0f} Elo"))
    tiles.append(("Games played", str(sum((r.get("match") or {}).get("games", 0) for r in rows))))
    tile_html = "".join(f'<div class="tile"><div class="v">{html.escape(v)}</div>'
                        f'<div class="k">{html.escape(k)}</div></div>' for k, v in tiles)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Chess Evolution Lab E1</title><style>{CSS % (COLOR['small'][0], COLOR['big'][0], COLOR['small'][1], COLOR['big'][1])}</style></head>
<body><main>
<p class="muted">Chess Evolution Lab · E1 · updated {html.escape(meta['updated'])}</p>
<h1>How much chess knowledge fits in one megabyte?</h1>
<p class="sub">Stockfish 18's search stays fixed. Only its NNUE evaluation weights are compressed,
and each compressed net plays the original under identical conditions.</p>
<div class="tiles">{tile_html}</div>

<h2>What we know so far</h2>
<div class="card"><ul>
<li><b>8 bits is free.</b> INT8 feature transformers play level with the originals (big net +2 ± 28 Elo, small net −2 ± 35).</li>
<li><b>Below 8 bits, plain rounding breaks down.</b> At INT4 the big net loses 89 Elo and the small net 342; ternary, 2-bit and binary nets lose nearly every game.</li>
<li><b>Knowing which inputs matter helps most.</b> Most of the small net's input features are rarely active. Giving common features 8 bits and rare ones 4 bits or ternary (U1) costs about 36 Elo (±19, 800 games) at <b>1.36 MB</b>, under half the original 2.9 MB.</li>
<li><b>Confirmed on reserved seeds: at 0.75 and 1 MB, choosing precision by decision sensitivity beats choosing by activity</b> (+62 and +49 Elo, both seeds agree). At 1.25 and 1.5 MB there is no confirmed difference. The best confirmed 1 MB net plays at −69 ± 20; at 1.5 MB the finalists are 19 to 35 Elo below the original. Screening winners lost 15 to 40 Elo on fresh seeds, and the 1.25 MB net that screened at 0 confirmed at −29 ± 19.</li>
<li><b>Fixed distilled nets:</b> Q4 (947 KB) −103 ± 21 and Q5 (1.13 MB) −72 ± 20 on the reserved seeds. The earlier −113 and −64 came from nets before the fp16 fix and are not used.</li>
<li><b>Ranking inputs by their effect on decisions beats ranking by how often they occur.</b> The evolutionary search with decision sensitivity cut eval error by 13% at 1 MB and 24% at 0.75 MB. Activity ranking had put 245 rare but decisive features into the lowest-precision tier.</li>
<li><b>Decision test:</b> on 1,119 positions with one clearly best move, INT8 keeps 96.6% of the original's choices, Q5 94.7%, U1 94.0%, Q4 93.4%, U2 92.5%, ternary 79.9%. Endgames lose the most.</li>
<li><b>The lossless floor is about 2.4 MB</b> (about 6.8 bits per weight), so 1 MB cannot be reached without some loss.</li>
</ul></div>

{meta.get('confirm', '')}{meta.get('lab', '')}
<h2>Size against playing strength</h2>
<div class="card"><div class="legend"><span><i style="background:var(--s-big)"></i>Big net</span>
<span><i style="background:var(--s-small)"></i>Small net</span>
<span>hollow = lost every game</span></div>{chart(rows)}
<p class="muted">Elo is measured against the same net uncompressed (0 = no loss), with 95% error bars.
The dashed line is the 1 MB target.</p></div>

<h2>All variants</h2>
{table(rows, 'big')}{table(rows, 'small')}
<p class="muted">Size = our container (bit-packed codes, fp16 scales) compressed with xz, measured in bytes, not estimated;
decompressing it gives back the exact net. Stockfish file = the .nnue Stockfish loads (its own LEB128 compression).
Eval MAE is in Stockfish internal units on 3,000 positions per phase (about 200 units ≈ one pawn).
Speed is Stockfish's bench at depth 13, one thread.</p>

<h2>How it was measured</h2>
<ul>
<li>Engine: Stockfish 18 (tag sf_18, bench 2050811 reproduced), with a small patch that can force
the big or the small net and dump raw net outputs. Nets were recovered from the official Stockfish 18
build and checked against their SHA-256 names.</li>
<li>Matches: fastchess, {meta['pairs']} colour-reversed game pairs per variant, {meta['nodes']:,} nodes per move,
one thread, UHO_Lichess_4852_v1 openings in a fixed random order. Fixed nodes measure knowledge,
not speed, so results don't depend on the machine.</li>
<li>Small-net matches force the small net everywhere (normally Stockfish uses it only in lopsided positions);
big-net matches force the big net.</li>
<li>Fake quantisation: weights are quantised, then put back on Stockfish's integer grid, so the stock runtime
plays with exactly the information the packed file holds. Speed and memory therefore don't change yet;
a runtime that decodes packed weights is a later step.</li>
</ul>
<p class="muted">Stockfish and its networks are GPL-3.0. This page shows measurements only; the compressed nets are not redistributed.</p>
<div id="tip" role="tooltip"></div>
</main><script>{JS}</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs", type=int, default=100)
    ap.add_argument("--nodes", type=int, default=20000)
    ap.add_argument("--lab", help="lab.db of the Parallel Compression Lab")
    ap.add_argument("--confirm", help="results/e1-confirm.json")
    a = ap.parse_args()
    rows = load(a.work)
    os.makedirs(a.out, exist_ok=True)
    meta = {"updated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "pairs": a.pairs, "nodes": a.nodes,
            "lab": lab_section(a.lab), "confirm": confirm_section(a.confirm)}
    open(os.path.join(a.out, "index.html"), "w").write(page(rows, meta))
    json.dump(rows, open(os.path.join(a.out, "results.json"), "w"), default=str, indent=0)
    print(f"wrote {a.out}/index.html with {len(rows)} variants")


if __name__ == "__main__":
    main()
