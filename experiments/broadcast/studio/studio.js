// AI Laboratory Live — studio renderer. Draws only what the hub's state contains; it has no data of its own.
"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const stage = $("#stage");
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
let S = null;          // last state from the hub
let skew = 0;          // server clock - local clock (s)
const params = new URLSearchParams(location.search);

// ---------- fit the 1920x1080 stage to the window ----------
function fit() {
  const k = Math.min(innerWidth / 1920, innerHeight / 1080);
  stage.style.transform = `translate(-50%, -50%) scale(${k})`;   // centred at any window size
}
addEventListener("resize", fit); fit();

// ---------- clock ----------
const fmtTime = (t) => new Date(t * 1000).toLocaleTimeString("en-GB", { hour12: false });
function tickClock() {
  const now = Date.now() / 1000 + skew;
  $$('[data-bind="clock"]').forEach((e) => (e.textContent = fmtTime(now)));
  $$('[data-bind="date"]').forEach((e) => (e.textContent = new Date(now * 1000).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "long", year: "numeric" })));
}
setInterval(tickClock, 250); tickClock();

// ---------- connection ----------
function connect() {
  const es = new EventSource("/api/stream");
  es.addEventListener("state", (m) => {
    const msg = JSON.parse(m.data);
    skew = msg.state.now - Date.now() / 1000;
    render(msg.state, msg.event);
  });
  es.onerror = () => { es.close(); setTimeout(connect, 2000); };
}

// ---------- render ----------
let lastScene = null, lastFocus = null;
function render(st, ev) {
  S = st;
  const scene = st.scene, focus = st.focus || "none";
  if (lastScene && scene !== lastScene) { const w = $(".wipe"); w.classList.remove("go"); void w.offsetWidth; w.classList.add("go"); }
  stage.dataset.scene = scene; stage.dataset.focus = focus; stage.dataset.mode = st.mode;
  stage.dataset.onair = st.on_air ? "yes" : "no";
  lastScene = scene;
  $$('[data-bind="title"]').forEach((e) => (e.textContent = st.title));
  $('[data-bind="mode"]').textContent = { live: "LIVE", replay: "REPLAY", archive: "ARCHIVE", programme: "ON AIR", standby: "STANDBY" }[st.mode] || "STANDBY";
  const seg = st.segment;
  $('[data-bind="nowline"]').textContent = seg ? `NOW · ${seg.title.toUpperCase()}` : "AI LABORATORY LIVE";
  const next = st.programme[0];
  $('[data-bind="sbnote"]').textContent = next && st.programme_ref && st.programme_ref.startsWith("programme:director")
    ? `Back in a moment. Next: ${next.title} at ${next.when} (planned).`
    : "Nothing is running right now. The lab comes back on air when the next experiment starts.";
  renderCaption(st.commentary);
  $$(".tabs span").forEach((t) => {
    t.classList.toggle("on", t.dataset.tab === st.focus);
    t.classList.toggle("active-src", st.active.includes(t.dataset.tab));
  });
  renderHeadline(st.headline);
  renderTiles(st);
  renderFeed(st.feed);
  renderTicker(st.ticker);
  renderPanels(st, ev);
  renderStandby(st);
  if (focus !== lastFocus) lastFocus = focus;
}

function ago(t) {
  const d = Math.max(0, Date.now() / 1000 + skew - t);
  return d < 60 ? `${Math.round(d)} s ago` : d < 3600 ? `${Math.round(d / 60)} min ago` : `${(d / 3600).toFixed(1)} h ago`;
}
function renderHeadline(h) {
  const box = $(".headline");
  const stale = h && h.how === "stale";
  box.classList.toggle("stale", !!stale);
  $('[data-bind="kicker"]', box).textContent = stale ? `LAST SEEN ${ago(h.last_activity_at || h.at).toUpperCase()} · NOT LIVE`
    : (h?.kicker || "CURRENT EXPERIMENT");
  $('[data-bind="htitle"]', box).textContent = h?.title || "Waiting for the next event";
  $('[data-bind="hsub"]', box).textContent = h?.subtitle || "";
  $('[data-bind="href"]', box).textContent = h ? `${h.ref} · at source ${fmtTime(h.source_at ?? h.at)}` : "";
  const p = h?.progress, pb = $(".progress", box);
  pb.hidden = !p;
  if (p) updateProgress(h);
}
function updateProgress(h) {
  const p = h.progress;
  let done = p.done;
  if (p.rate && h.at) done = Math.min(p.total, Math.max(0, Math.floor((Date.now() / 1000 + skew - h.at) * p.rate)));
  const pct = p.total ? Math.round((100 * done) / p.total) : 0;
  $('[data-bind="plabel"]').textContent = `${done.toLocaleString("en-GB")} / ${p.total.toLocaleString("en-GB")} ${p.label || ""}`;
  $('[data-bind="pvalue"]').textContent = pct + "%";
  $(".pbar i").style.width = pct + "%";
}

// metric tiles: what the current focus measures first, then lab systems; only metrics the hub has (it drops stale ones)
const ORDER = {
  results: [],
  ai: ["workbench.tok_s", "workbench.queued", "workbench.workers"],
  chess: ["chess.eval"],
  dreamforge: [], engineering: [], none: [],
};
const SYS = ["system.gpu_temp", "system.gpu_util", "system.vram", "system.gpu_power", "system.cpu_temp", "system.load"];
const NOTE = { results: "results file", workbench: "Workbench journal", chess: "Stockfish via ChessBot", system: "lab sensors", dreamforge: "DreamForge", git: "git" };
let prevVals = {};
function tileHTML(k, m) {
  const hot = (k.endsWith("temp") && m.value >= 85) ? " hot" : "";
  const unit = m.unit ? `<small>${esc(m.unit)}</small>` : "";
  const age = Date.now() / 1000 + skew - m.at;
  return `<div class="tile${hot}" data-k="${esc(k)}"><div class="v">${esc(m.value)}${unit}</div><div class="l">${esc(m.label)}</div><div class="n">${esc(m.note || NOTE[m.source] || m.source)}${age > 10 ? ` · ${ago(m.at)}` : ""}</div></div>`;
}
function renderTiles(st) {
  const keys = [...(ORDER[st.focus || "none"] || []), ...SYS].filter((k) => st.metrics[k]).slice(0, 6);
  const box = $(".tiles");
  box.innerHTML = keys.map((k) => tileHTML(k, st.metrics[k])).join("") ||
    `<div class="tile wide"><div class="l">NO LIVE MEASUREMENTS</div><div class="n">tiles appear when a source reports one</div></div>`;
  if (keys.length % 2 === 1) box.lastElementChild.classList.add("wide");
  keys.forEach((k) => {
    const v = st.metrics[k].value;
    if (prevVals[k] !== undefined && prevVals[k] !== v) $(`.tile[data-k="${CSS.escape(k)}"]`, box)?.classList.add("flash");
    prevVals[k] = v;
  });
}

function renderFeed(feed) {
  const ol = $(".feed");
  const have = new Set($$("li", ol).map((l) => l.dataset.seq));
  const want = feed.map((f) => String(f.seq));
  if (want.join() === [...have].join()) return;
  ol.innerHTML = feed.length ? feed.map((f) =>
    `<li data-seq="${f.seq}" class="${esc(f.level)}${f.replay ? " replay" : ""}${f.archive ? " archive" : ""}"${have.has(String(f.seq)) ? ' style="animation:none"' : ""}><span class="tm">${fmtTime(f.at)}</span><span class="tx">${esc(f.text)}</span></li>`).join("")
    : `<li class="none">Nothing has happened yet this session.</li>`;
}

let tickerKey = null, tickerX = 0, tickerW = 0;
function renderTicker(items) {
  const key = items.map((i) => i.seq).join();
  if (key === tickerKey) return;
  tickerKey = key;
  const tag = { verified: "VERIFIED", reviewed: "REVIEWED", failed: "FAILED", finding: "FINDING", result: "RESULT", milestone: "DONE" };
  const html = items.length ? items.map((i) => `<span class="${esc(i.level)}"><i>${tag[i.level] || "NEW"}</i>${esc(i.text)}</span>`).join("")
    : `<span><i>LAB</i>No results yet this session</span>`;
  const tr = $(".ttrack");
  tr.innerHTML = html + html;    // two copies for a seamless loop
  tickerW = tr.scrollWidth / 2;
}
function animTicker(t0) {
  let last = performance.now();
  const step = (t) => {
    const dt = (t - last) / 1000; last = t;
    if (tickerW > 0) { tickerX = (tickerX + dt * 90) % tickerW; $(".ttrack").style.transform = `translateX(${-tickerX}px)`; }
    requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}
animTicker();

// ---------- focus panels ----------
function renderPanels(st, ev) {
  const P = st.panels;
  panelAI(P.ai); panelChess(P.chess); panelDF(P.dreamforge); panelEng(P.engineering);
  panelResults(P.results);
  for (const f of ["ai", "chess", "dreamforge", "engineering", "results"]) {
    const el = $(`.panel[data-panel="${f}"]`), p = P[f];
    const stale = !!p && p.how === "stale";
    el.classList.toggle("stale", stale);
    let tag = $(".staletag", el);
    if (stale) {
      if (!tag) { tag = document.createElement("div"); tag.className = "staletag"; el.prepend(tag); }
      tag.textContent = `Last seen ${fmtTime(p.last_activity_at || p.at)} (${ago(p.last_activity_at || p.at)}) · not live`;
    } else if (tag) tag.remove();
  }
}
const waiting = (t) => `<div class="waiting">${esc(t)}</div>`;

function panelAI(p) {
  const el = $('.panel[data-panel="ai"]');
  if (!p) { el.innerHTML = waiting("No Workbench run on air"); return; }
  const rows = p.tasks.map((t) =>
    `<li class="s-${esc(t.state)}" style="margin-left:${t.depth * 34}px"><span class="dot"></span><span class="t">${esc(t.title)}</span>` +
    `<span class="att">${t.attempts ? t.attempts + (t.attempts > 1 ? " attempts" : " attempt") : ""}</span>` +
    `<span class="st">${esc(t.state === "done" && t.level ? t.level : t.state)}</span></li>`).join("");
  const more = p.more ? `<li class="s-queued"><span></span><span class="t" style="color:var(--ink-3)">+ ${p.more} more tasks</span></li>` : "";
  const f = (p.findings || []).length ? `<div class="findings"><b>LATEST FINDINGS</b>${p.findings.map(esc).join("<br>")}</div>` : "";
  el.innerHTML = `<ol class="tree-rows">${rows}${more}</ol>${f}`;
}

const GLYPH = { k: "♚", q: "♛", r: "♜", b: "♝", n: "♞", p: "♟" };
function squares(fen) {
  const out = [];
  for (const row of fen.split(" ")[0].split("/"))
    for (const c of row) { if (/\d/.test(c)) for (let i = 0; i < +c; i++) out.push(null); else out.push(c); }
  return out;
}
function sqIndex(uci) { return uci ? (8 - +uci[1]) * 8 + (uci.charCodeAt(0) - 97) : -1; }
function evalHeight(e) {
  if (!e || !e.white) return 50;
  if (e.white.unit === "mate") return e.white.value > 0 ? 100 : 0;
  const cp = Math.max(-1000, Math.min(1000, e.white.value));
  return 50 + 50 * (2 / (1 + Math.exp(-cp / 250)) - 1);
}
function panelChess(p) {
  const el = $('.panel[data-panel="chess"]');
  if (!p) { el.innerHTML = waiting("No chess game on air"); return; }
  const sq = squares(p.fen);
  const lm = p.last?.uci, from = sqIndex(lm?.slice(0, 2)), to = sqIndex(lm?.slice(2, 4));
  const kingSq = p.check ? sq.findIndex((c) => c === (p.to_move === "white" ? "K" : "k")) : -1;
  const cells = sq.map((c, i) => {
    const light = ((i >> 3) + (i & 7)) % 2 === 0;
    const cls = `sq ${light ? "l" : "d"}${i === from || i === to ? " hl" : ""}${i === kingSq ? " chk" : ""}`;
    return `<div class="${cls}">${c ? `<span class="pc ${c === c.toUpperCase() ? "w" : "b"}">${GLYPH[c.toLowerCase()]}</span>` : ""}</div>`;
  }).join("");
  const cur = p.eval && p.eval.ply === p.ply ? p.eval : null;
  const evText = cur ? cur.text : "…";
  const mv = p.moves.map((m, i) => {
    const n = p.ply - p.moves.length + i;          // ply index of this move (0-based)
    return (n % 2 === 0 ? `<b>${n / 2 + 1}.</b>` : "") + esc(m);
  }).join(" ");
  const last = p.last ? `<div class="lastmove"><div class="san">${esc(p.last.san)}</div>` +
      `<div class="why">${esc(p.last.by)} · personality reason: ${esc((p.last.reason || "").replace(/_/g, " "))}</div>` +
      `<div class="eng ${p.last.agrees ? "agr" : "dis"}">${p.last.agrees ? "✓ Stockfish agrees" : "Stockfish preferred " + esc(p.last.engine_best)}</div></div>`
    : `<div class="lastmove"><div class="why">Game starting</div></div>`;
  const st = (p.standings || []).length ? `<div class="standings"><b>STANDINGS (GAMES ON AIR)</b>${p.standings.map((r) => `${esc(r.name)} ${r.points}/${r.played}`).join(" · ")}</div>` : "";
  el.innerHTML = `<div class="chess"><div class="evalbar" title="Stockfish evaluation, White's view"><i style="height:${evalHeight(cur)}%"></i><span style="top:6px;color:#eef3f8">${cur && evalHeight(cur) < 50 ? esc(evText) : ""}</span><span style="bottom:6px;color:#1a1f27">${!cur || evalHeight(cur) >= 50 ? esc(evText) : ""}</span></div>` +
    `<div class="board">${cells}</div><div class="chess-side"><div class="players">` +
    `<div class="${p.to_move === "black" ? "tm" : ""}"><i style="background:#10161f"></i>${esc(p.black)}</div>` +
    `<div class="${p.to_move === "white" ? "tm" : ""}"><i style="background:#fff"></i>${esc(p.white)}</div></div>` +
    `${last}<div class="movelist">${mv}</div>${st}</div></div>`;
}

// DreamForge: draw the renderer's own operations onto a canvas, in order, at the hub's playback rate
const DF = { url: null, ops: null, drawn: 0, ctx: null, scale: 1, panel: null };
async function panelDF(p) {
  const el = $('.panel[data-panel="dreamforge"]');
  if (!p) { el.innerHTML = waiting("No painting on air"); return; }
  DF.panel = p;
  if (p.ops_url !== DF.url) {
    DF.url = p.ops_url; DF.ops = null; DF.drawn = 0;
    const maxW = 760, maxH = 480;
    const s = Math.min(maxW / p.width, maxH / p.height);
    DF.scale = s;
    el.innerHTML = `<div class="df"><canvas width="${Math.round(p.width * s)}" height="${Math.round(p.height * s)}"></canvas>` +
      `<div class="df-side"><div class="df-phase"></div><ol class="df-phases">${p.phases.map((ph) => `<li>${esc(ph)}</li>`).join("")}</ol>` +
      `<div class="df-op"></div><div class="palette">${p.palette.map((h) => `<i style="background:${esc(h)}"></i>`).join("")}</div>` +
      `<div class="df-note">Playback of DreamForge's own operation list at ${p.ops_per_s} operations a second.<br>The final texture pass is not drawn here.</div></div></div>`;
    DF.ctx = $("canvas", el).getContext("2d");
    const url = p.ops_url;
    const doc = await (await fetch(url)).json();
    if (DF.url === url) DF.ops = doc.ops;
  }
}
function drawOp(ctx, o, s) {
  if (o.kind === "ground") { ctx.fillStyle = o.hex; ctx.fillRect(0, 0, ctx.canvas.width, ctx.canvas.height); return; }
  if (o.kind === "stroke") {
    ctx.strokeStyle = o.hex; ctx.fillStyle = o.hex; ctx.lineWidth = Math.max(1, o.w * s); ctx.lineCap = "round"; ctx.lineJoin = "round";
    if (o.pts.length === 1) { ctx.beginPath(); ctx.arc(o.pts[0][0] * s, o.pts[0][1] * s, Math.max(0.5, o.w * s / 2), 0, 7); ctx.fill(); return; }
    ctx.beginPath(); ctx.moveTo(o.pts[0][0] * s, o.pts[0][1] * s);
    for (let i = 1; i < o.pts.length; i++) ctx.lineTo(o.pts[i][0] * s, o.pts[i][1] * s);
    ctx.stroke(); return;
  }
  if (o.kind === "mark") {
    ctx.fillStyle = o.hex; ctx.beginPath();
    ctx.ellipse(o.cx * s, o.cy * s, Math.max(0.5, o.rx * s), Math.max(0.5, o.ry * s), (o.ang * Math.PI) / 180, 0, 7); ctx.fill();
  }
}
function dfFrame() {
  const p = DF.panel;
  if (p && DF.ops && DF.ctx) {
    const target = Math.min(DF.ops.length, Math.max(0, Math.floor((Date.now() / 1000 + skew - p.at) * p.ops_per_s)));
    if (target < DF.drawn) { DF.drawn = 0; }
    for (; DF.drawn < target; DF.drawn++) drawOp(DF.ctx, DF.ops[DF.drawn], DF.scale);
    const o = DF.ops[Math.max(0, DF.drawn - 1)];
    const el = $('.panel[data-panel="dreamforge"]');
    if (o) {
      const ph = o.phase ?? 0;
      $(".df-phase", el).textContent = `Phase ${ph + 1}: ${p.phases[ph] || ""}`;
      $$(".df-phases li", el).forEach((li, i) => { li.className = i < ph ? "past" : i === ph ? "cur" : ""; });
      $(".df-op", el).textContent = o.kind === "finish" ? "final surface pass" :
        `op ${(DF.drawn).toLocaleString("en-GB")} · ${o.brush || o.kind} · ${o.layer || ""}${o.dir ? " · " + o.dir : ""}`;
    }
    if (S?.headline?.progress?.rate) updateProgress(S.headline);
  }
  requestAnimationFrame(dfFrame);
}
requestAnimationFrame(dfFrame);

function panelEng(p) {
  const el = $('.panel[data-panel="engineering"]');
  if (!p) { el.innerHTML = waiting("No engineering activity on air"); return; }
  el.innerHTML = `<ol class="commits">${p.commits.map((c) =>
    `<li><span class="sha">${esc(c.sha.slice(0, 7))}</span><span class="sub">${esc(c.subject)}</span>` +
    `<span class="st">${c.files} files <span class="a">+${c.ins}</span> <span class="d">−${c.dels}</span></span></li>`).join("")}</ol>`;
}

function panelResults(p) {
  const el = $('.panel[data-panel="results"]');
  if (!p) { el.innerHTML = waiting("No results on air"); return; }
  const c = p.card;
  const out = c.outcome === "negative" ? "NEGATIVE RESULT" : c.outcome === "win" ? "MEASURED RESULT" : "RESULT";
  el.innerHTML = `<div class="res"><div class="res-main"><span class="res-out ${esc(c.outcome)}">${out} · ${esc(c.date)}</span>` +
    `<div class="res-val">${esc(c.value)}<small>${esc(c.unit)}</small></div>` +
    `<div class="res-cmp">${esc(c.compare)}</div>` +
    `<div class="res-quote"><b>QUOTED FROM ${esc(c.file)} @ ${esc(p.rev)}</b>${c.quote.map(esc).join("<br>")}</div></div>` +
    `<ol class="res-list">${p.others.map((o, i) => `<li class="${i === p.index ? "cur" : ""} ${esc(o.outcome)}">${esc(o.title)}<b>${esc(o.value)} ${esc(o.unit)}</b></li>`).join("")}</ol></div>`;
}

let capKey = null, capTimer = null;
function renderCaption(lines) {
  const box = $(".caption"), c = lines && lines[0];
  const fresh = c && Date.now() / 1000 + skew - c.at < 90;
  box.hidden = !fresh;
  if (!fresh || c.ref === capKey) return;
  capKey = c.ref;
  const el = $(".captext", box);
  el.textContent = "";
  clearInterval(capTimer);
  let i = 0;
  capTimer = setInterval(() => { el.textContent = c.text.slice(0, ++i); if (i >= c.text.length) clearInterval(capTimer); }, 28);
}
setInterval(() => { if (S) renderCaption(S.commentary); }, 5000);

// ---------- standby ----------
function rel(t) {
  const d = Math.max(0, Date.now() / 1000 + skew - t);
  if (d < 90) return "just now";
  if (d < 3600) return Math.round(d / 60) + " min ago";
  if (d < 86400) return Math.round(d / 3600) + " h ago";
  return Math.round(d / 86400) + " d ago";
}
function renderStandby(st) {
  $(".sb-programme").innerHTML = st.programme.length ? st.programme.map((i) =>
    `<li><span class="w">${esc(i.when || "next")}</span><span class="x">${esc(i.title)}${i.note ? `<small>${esc(i.note)}</small>` : ""}</span></li>`).join("")
    : `<li class="none">Nothing scheduled yet.</li>`;
  const last = (st.ticker.length ? st.ticker : st.feed).slice(0, 4);
  $(".sb-last").innerHTML = last.length ? last.map((i) =>
    `<li><span class="w">${rel(i.at)}</span><span class="x">${esc(i.text)}</span></li>`).join("")
    : `<li class="none">Nothing on air yet this session.</li>`;
  const keys = SYS.filter((k) => st.metrics[k]).slice(0, 4);
  $(".sb-tiles").innerHTML = keys.map((k) => tileHTML(k, st.metrics[k])).join("") || `<div class="none" style="color:var(--ink-3)">No sensor readings.</div>`;
}

// ---------- operator keys (only in the operator's own browser, as /?operator&token=...): 1-4 focus, A auto, S standby, L lab ----------
if (params.has("operator")) {
  addEventListener("keydown", (e) => {
    const map = { "1": { focus: "ai" }, "2": { focus: "chess" }, "3": { focus: "dreamforge" }, "4": { focus: "engineering" }, "5": { focus: "results" },
      a: { focus: "auto", scene: "auto" }, s: { scene: "standby" }, l: { scene: "lab" } };
    const body = map[e.key.toLowerCase()];
    if (body) fetch("/api/control", { method: "POST", body: JSON.stringify(body),
      headers: { "Content-Type": "application/json", "X-Broadcast-Token": params.get("token") || "" } });
  });
}

connect();
