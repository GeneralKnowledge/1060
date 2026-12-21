// The Living Village viewer: a client of the simulation. Everything it shows comes from the export written
// by `python -m history_engine.people.visual` (data-<window>.json beside this page). Nothing is simulated here. The
// viewer decides only: where inside a place a figure stands, how a figure walks between two places, the
// scenery (river, woodland, roads, season colours), and the wording of chronicle summaries, which only group
// and count records and always list the records they rest on.
{
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const NS = "http://www.w3.org/2000/svg";
const W = 1200, H = 760;

const ACT = {fields: "working the household's fields", demesne: "doing week-work on the lord's demesne",
  animals: "tending the animals on the common", mend_house: "mending the house", mill_works: "repairing the mill",
  mill: "working the mill", smithy: "working at the forge", church: "serving at the church", oversee: "overseeing the demesne",
  housework: "keeping house", rest: "resting at home"};
const AWAY = {levy: "with the fyrd", town: "gone to town", greenwood: "outlawed in the greenwood", retinue: "in the lord's retinue", fled: "fled"};
const SRC = {"word of mouth": "word of mouth", traveller: "a traveller", messenger: "the lord's messenger", summons: "the summons", eyewitness: "being there"};
const SEASON = {Aug: ["#86964f", "#c9a64a", "#3f5e2c"], Sep: ["#82904f", "#b59a5a", "#4d5f2a"], Oct: ["#7d8549", "#8a6d45", "#7a5a24"],
  Nov: ["#76794a", "#7a6342", "#6b4a26"], Dec: ["#8a8d74", "#8b8471", "#4c4a3c"], Jan: ["#8d9079", "#8d8775", "#4a4a3e"],
  Feb: ["#848a68", "#7f7b5e", "#4f5040"], Mar: ["#7f8c5c", "#7d7a52", "#4f5a34"], Apr: ["#7e9a55", "#8a9a4c", "#4d6a2e"],
  May: ["#7aa152", "#93a84a", "#3d6a2c"], Jun: ["#7a9f4e", "#a9ab4a", "#36602a"], Jul: ["#7f9a4f", "#b8a24a", "#35562a"]};
const WINDOWS = {"1103": "Apr 1103 to Sep 1104: thefts, suspicion and the hundred court", "1066": "Aug 1066 to Feb 1067: news of Hastings"};
const WIN = WINDOWS[new URLSearchParams(location.search).get("w")] ? new URLSearchParams(location.search).get("w") : "1103";

let D, T = 0, playing = false, speed = 1, lastMonth = -1, tab = "life", follow = false;
let sel = null, view = "person", house = null, rumour = null, onlySel = false, everyday = false;
let truth = false, about = null, caseId = null, theirWorld = false, lineRoot = null;   // truth: the reality layer (the engine's truth) is shown
const rec = {}, everyone = {}, monthOf = {}, hues = {}, kids = {};
let stories = [];

fetch(`data-${WIN}.json`).then(async r => {
  const total = +r.headers.get("content-length") || 0, rd = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const {done, value} = await rd.read();
    if (done) break;
    parts.push(value); got += value.length;
    $("run").textContent = `Loading the simulation export… ${(got / 1048576).toFixed(1)} MB` + (total ? ` of ${(total / 1048576).toFixed(1)}` : "");
  }
  D = JSON.parse(await new Blob(parts).text());
  boot();
}).catch(e => { $("run").textContent = `Could not load data-${WIN}.json: ` + e; });

function unpack() {             // the export keeps repeated values once; expand them, and rebuild each month's relationships
  let rels = new Map();
  D.months.forEach(m => {
    Object.values(m.people).forEach(p => (D.packed || []).forEach(k => { if (typeof p[k] === "number") p[k] = D.objs[p[k]]; }));
    if (m.rels_delta) {
      rels = new Map(rels);
      m.rels_delta.forEach(([a, b, aff, riv, tr, last]) => {
        const k = D.ids[a] + "|" + D.ids[b];
        if (aff === null) rels.delete(k); else rels.set(k, {a: D.ids[a], b: D.ids[b], affection: aff, rivalry: riv, trust: tr, last});
      });
      m.rels = [...rels.values()];
    }
  });
}

function boot() {
  unpack();
  $("win").innerHTML = Object.entries(WINDOWS).map(([k, l]) => `<option value="${k}" ${k === WIN ? "selected" : ""}>${esc(l)}</option>`).join("");
  $("win").onchange = e => { location.search = "?w=" + e.target.value; };
  D.records.forEach(r => { rec[r.id] = r; r.cause.forEach(c => (kids[c] = kids[c] || []).push(r.id)); });
  D.months.forEach(m => { monthOf[m.unit] = m; Object.values(m.people).forEach(p => everyone[p.id] = p); });
  const hids = [...new Set(D.months.flatMap(m => Object.keys(m.houses)))].sort();
  hids.forEach((h, i) => hues[h] = (i * 137.5 + 20) % 360);
  const M = D.meta;
  $("run").textContent = `${M.settlement_name}${M.domesday ? " (Domesday place; households as recorded in 1086)" : ""} · seed ${M.seed} · ${M.scenario === "record" ? "the recorded history" : "scenario " + M.scenario} · ${M.start} to ${M.end}`;
  $("scrub").max = D.weeks.length - 1;
  layout();
  drawStatic();
  stories = buildStories();
  const lordH = Object.values(D.months[1].houses).find(h => h.class === "lord");
  const last = D.months[D.months.length - 1].people;
  const accuser = D.records.find(r => r.unit >= D.months[1].unit && r.action === "accuse_at_court");
  const score = id => D.records.filter(r => r.unit >= D.months[1].unit && !r.later && r.category !== "everyday" && involves(r, id)).length
    + ((last[id]?.beliefs || []).some(i => D.beliefs[i].accepted && !D.beliefs[i].true) ? 3 : 0);
  const first = Object.values(D.months[1].people).filter(p => p.alive && p.age >= 16 && (!lordH || p.household !== lordH.id))
    .sort((a, b) => score(b.id) - score(a.id))[0];
  select(accuser ? accuser.actor : first ? first.id : null);
  setT(0.3);
  requestAnimationFrame(tick);
}

// ---------------------------------------------------------------- time

const week = () => D.weeks[Math.min(D.weeks.length - 1, Math.floor(T))];
const snap = () => monthOf[week().unit];
const nameOf = id => everyone[id] ? everyone[id].name : (D.names && D.names[id]) || (id || "someone");
const short = n => String(n).split(/[ ,]/)[0];

function setT(t) {
  T = Math.max(0, Math.min(D.weeks.length - 1 + 0.999, t));
  const w = week();
  $("scrub").value = Math.floor(T);
  $("when").textContent = `${w.when} · week ${w.week} of 4`;
  if (w.unit !== lastMonth) { lastMonth = w.unit; monthChanged(); }
}
function monthChanged() { stats(); drawSeason(); drawCrofts(); drawGraves(); renderChron(); renderSide(); drawFog(); }
function weekChanged() { if (view === "person") renderNow(); if (view === "house") renderSide(); drawFog(); }

let prev = 0;
function tick(now) {
  const dt = Math.min(0.1, (now - prev) / 1000); prev = now;
  if (playing) {
    const t = T + dt * speed / 3;
    if (t >= D.weeks.length) { playing = false; $("play").textContent = "Play"; }
    else { const before = Math.floor(T); setT(t); if (Math.floor(T) !== before) weekChanged(); }
  }
  drawPeople();
  camera();
  requestAnimationFrame(tick);
}

const stop = () => { playing = false; $("play").textContent = "Play"; };
$("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "Pause" : "Play"; if (playing && T >= D.weeks.length - 1) setT(0); };
$("back").onclick = () => { stop(); setT(Math.floor(T) - 0.7); weekChanged(); };
$("fwd").onclick = () => { stop(); setT(Math.floor(T) + 1.3); weekChanged(); };
$("scrub").oninput = e => { setT(+e.target.value + 0.3); weekChanged(); };
$("speed").onchange = e => speed = +e.target.value;
$("follow").onclick = e => { follow = !follow; e.target.setAttribute("aria-pressed", follow); };
$("f-sel").onclick = e => { onlySel = !onlySel; e.target.setAttribute("aria-pressed", onlySel); renderChron(); };
$("f-every").onclick = e => { everyday = !everyday; e.target.setAttribute("aria-pressed", everyday); renderChron(); };
$("dlgx").onclick = () => $("dlg").close();
$("world").onclick = e => { theirWorld = !theirWorld; e.target.setAttribute("aria-pressed", theirWorld); drawFog(); };
$("truth").onclick = e => { truth = !truth; e.target.setAttribute("aria-pressed", truth); renderSide(); renderChron(); };
document.querySelectorAll("nav.views [data-view]").forEach(b => b.onclick = () => {
  view = b.dataset.view;
  if (view === "case" && !caseId) caseId = (cases()[0] || {}).id || null;
  if (view === "line") lineRoot = sel;
  renderSide(); drawFog();
});
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT" || $("dlg").open) return;
  if (e.key === " ") { e.preventDefault(); $("play").click(); }
  if (e.key === "ArrowRight") $("fwd").click();
  if (e.key === "ArrowLeft") $("back").click();
});

// ---------------------------------------------------------------- header figures (counted from the month's snapshot)

function wrongBelievers(m) {
  return Object.values(m.people).filter(p => p.alive && p.beliefs.some(i => D.beliefs[i].accepted && !D.beliefs[i].true));
}
function stats() {
  const m = snap(), ps = Object.values(m.people);
  const alive = new Set(ps.filter(p => p.alive).map(p => p.id));
  const fig = [
    [ps.filter(p => p.alive && !p.away).length, "in the village"],
    [Object.values(m.houses).filter(h => h.members.length).length, "households"],
    [ps.filter(p => p.alive && p.away && p.away !== "retinue").length, "away"],
    [ps.filter(p => !p.alive && p.died).length, `died since ${D.months[0].when}`],
    [wrongBelievers(m).length, "believe a false report"],
    [m.rels.filter(r => r.rivalry >= 0.5 && alive.has(r.a) && alive.has(r.b)).length, "bitter rivalries"],
    [m.debts.filter(d => (m.houses[d.debtor] || {members: []}).members.length).length, "unpaid debts"]];
  $("stats").innerHTML = fig.map(([n, l]) => `<div class="stat"><b>${n}</b><span>${l}</span></div>`).join("");
}

// ---------------------------------------------------------------- the map

const G = {}, A = {};
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function label(g, x, y, text, size = 14, fill = "#1d2118", anchor = "middle", weight = 700) {
  const t = el("text", {x, y, "font-size": size, fill, "text-anchor": anchor, "font-weight": weight, class: "svgt"}, g);
  t.textContent = text;
  return t;
}
function plate(g, x, y, text, size = 13) {         // a label on a small dark plate, readable on any ground
  const w = text.length * size * 0.5 + 16;
  el("rect", {x: x - w / 2, y: y - size + 1, width: w, height: size + 8, rx: (size + 8) / 2, fill: "#161a15d0"}, g);
  return label(g, x, y + 3, text, size, "#ece6d6", "middle", 500);
}

const hname = h => !h ? "" : /^dom:|^h\d/.test(h.name) ? "household " + h.id.split(":").pop() + " (no head)" : h.name;
let _houses = null;                                 // households someone lived in during the window
const allHouses = () => _houses || (_houses = [...new Set(D.months.flatMap(mm => Object.keys(mm.houses).filter(h => mm.houses[h].members.length)))].sort()
  .map(h => { for (const mm of D.months) if (mm.houses[h] && mm.houses[h].members.length) return mm.houses[h]; }));

function layout() {
  const hs = allHouses();
  const lord = hs.find(h => h.class === "lord"), priest = hs.find(h => h.class === "priest");
  A.demesne = {x: 430, y: 58, w: 440, h: 140};
  A.hall = {x: 470, y: 242, w: 92, h: 34, s: 22, croft: {x: 440, y: 205, w: 150, h: 92}};
  A.church = {x: 708, y: 252, w: 64, h: 26, s: 18};
  A.churchyard = {x: 790, y: 220, w: 100, h: 74};
  A.common = {x: 905, y: 168, w: 170, h: 170};
  A.smithy = {x: 935, y: 452, w: 44, h: 20, s: 14};
  A.mill = {x: 168, y: 372, w: 46, h: 22, s: 14};
  A.mill_works = A.mill;
  A.away = {x: 1015, y: 520, w: 175, h: 225};
  if (lord) A["house:" + lord.id] = A.hall;
  if (priest) A["house:" + priest.id] = {x: 618, y: 262, w: 36, h: 18, s: 12, croft: {x: 600, y: 230, w: 78, h: 64}, h0: priest};
  const rest = hs.filter(h => h !== lord && h !== priest);
  const n = rest.length, top = Math.ceil(n / 2);
  rest.forEach((h, i) => {
    const row = i < top ? 0 : 1, k = row ? i - top : i, cnt = row ? n - top : top;
    const cw = 600 / Math.max(1, cnt);
    const cx = 290 + k * cw;
    const croft = {x: cx, y: row ? 418 : 318, w: cw - 6, h: 70};
    A["house:" + h.id] = {x: cx + 8, y: croft.y + (row ? 18 : 30), w: Math.min(30, cw - 26), h: 14, s: 10, croft, h0: h};
  });
  const land = hs.filter(h => h.land > 0 && h.class !== "lord");
  const tot = land.reduce((s, h) => s + h.land, 0);
  let x = 270;
  land.forEach(h => {
    const w = Math.max(14, 700 * h.land / tot);
    A["holding:" + h.id] = {x, y: 520, w: w - 3, h: 215, strip: true, h0: h};
    x += w;
  });
}

// a building in a 2.5D view (light from the upper left): front wall, side wall, gabled roof, shadow
function building(g, a, roof, wall, opts = {}) {
  const {x, w, h, s} = a, y = a.y, rh = opts.rh ?? Math.max(10, w * 0.38);
  el("polygon", {points: `${x + 4},${y + h} ${x + w + s + 6},${y + h - s + 2} ${x + w + s + 14},${y + h + 4} ${x + 8},${y + h + 6}`, fill: "#00000033"}, g);
  el("rect", {x, y, width: w, height: h, fill: wall}, g);
  el("polygon", {points: `${x + w},${y} ${x + w + s},${y - s} ${x + w + s},${y - s + h} ${x + w},${y + h}`, fill: wall}, g);
  el("polygon", {points: `${x + w},${y} ${x + w + s},${y - s} ${x + w + s},${y - s + h} ${x + w},${y + h}`, fill: "#0000002a"}, g);
  el("polygon", {points: `${x},${y} ${x + w / 2},${y - rh} ${x + w / 2 + s},${y - rh - s} ${x + s},${y - s}`, fill: roof}, g);
  el("polygon", {points: `${x},${y} ${x + w / 2},${y - rh} ${x + w / 2 + s},${y - rh - s} ${x + s},${y - s}`, fill: "#00000026"}, g);
  el("polygon", {points: `${x + w / 2},${y - rh} ${x + w / 2 + s},${y - rh - s} ${x + w + s},${y - s} ${x + w},${y}`, fill: roof}, g);
  el("polygon", {points: `${x},${y} ${x + w / 2},${y - rh} ${x + w},${y}`, fill: wall}, g);
  el("path", {d: `M${x} ${y}L${x + w / 2} ${y - rh}L${x + w} ${y}`, stroke: "#00000040", fill: "none"}, g);
  if (!opts.nodoor) el("rect", {x: x + w * 0.42, y: y + h * 0.35, width: Math.max(4, w * 0.16), height: h * 0.65, fill: "#3a2a1c"}, g);
  if (opts.broken) el("polygon", {points: `${x + w * 0.6},${y - rh * 0.55} ${x + w * 0.8},${y - rh * 0.25} ${x + w * 0.7 + s * 0.5},${y - rh * 0.3 - s * 0.5}`, fill: "#2a1d12"}, g);
}

function tree(g, x, y, r, crown) {
  el("ellipse", {cx: x + r * 0.4, cy: y + r * 0.9, rx: r * 0.9, ry: r * 0.35, fill: "#00000026"}, g);
  el("rect", {x: x - 1.5, y: y, width: 3, height: r * 0.8, fill: "#4a3620"}, g);
  el("circle", {cx: x, cy: y - r * 0.3, r, fill: crown}, g);
  el("circle", {cx: x - r * 0.35, cy: y - r * 0.65, r: r * 0.45, fill: "#ffffff1c"}, g);
}

function drawStatic() {
  const svg = $("map");
  svg.innerHTML = "";
  const defs = el("defs", {}, svg);
  defs.innerHTML = `<linearGradient id="river" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#6a9cba"/><stop offset="1" stop-color="#3f6f8f"/></linearGradient>`;
  G.camera = el("g", {}, svg);
  const C = G.camera;
  G.ground = el("rect", {x: -600, y: -400, width: W + 1200, height: H + 800, fill: "#7d8f55"}, C);
  G.scenery = el("g", {}, C);
  el("path", {d: "M130 0C160 120 250 220 205 330 160 440 120 540 200 640 240 690 250 730 255 760", stroke: "url(#river)", "stroke-width": 30, fill: "none", "stroke-linecap": "round"}, G.scenery);
  el("path", {d: "M0 405H1200", stroke: "#b9a77d", "stroke-width": 16, fill: "none"}, G.scenery);
  el("path", {d: "M735 405V290M515 405V290M205 384H262", stroke: "#b9a77d", "stroke-width": 9, fill: "none"}, G.scenery);
  G.trees = el("g", {}, C);
  G.fields = el("g", {}, C);
  G.places = el("g", {}, C);
  const P = G.places;
  el("rect", {x: A.demesne.x, y: A.demesne.y, width: A.demesne.w, height: A.demesne.h, rx: 6, fill: "#9aa25e"}, P);
  for (let y = A.demesne.y + 30; y < A.demesne.y + A.demesne.h; y += 10) el("path", {d: `M${A.demesne.x + 4} ${y}H${A.demesne.x + A.demesne.w - 4}`, stroke: "#0000000f", "stroke-width": 3}, P);
  plate(P, A.demesne.x + A.demesne.w / 2, A.demesne.y + 20, "the lord's demesne");
  el("rect", {x: A.common.x, y: A.common.y, width: A.common.w, height: A.common.h, rx: 40, fill: "#93b263"}, P);
  plate(P, A.common.x + A.common.w / 2, A.common.y + 22, "common pasture");
  el("rect", {x: A.churchyard.x, y: A.churchyard.y, width: A.churchyard.w, height: A.churchyard.h, rx: 4, fill: "#6f8350", stroke: "#4e5b39", "stroke-dasharray": "3 2"}, P);
  label(P, A.churchyard.x + A.churchyard.w / 2, A.churchyard.y + A.churchyard.h + 15, "churchyard", 13);
  building(P, A.church, "#6b6e72", "#d8d2c0", {rh: 16});
  el("rect", {x: A.church.x - 14, y: A.church.y - 26, width: 16, height: 52, fill: "#d8d2c0"}, P);
  el("polygon", {points: `${A.church.x - 14},${A.church.y - 26} ${A.church.x - 6},${A.church.y - 40} ${A.church.x + 2},${A.church.y - 26}`, fill: "#6b6e72"}, P);
  label(P, A.church.x + A.church.w / 2, A.church.y + A.church.h + 15, "church", 13);
  building(P, A.smithy, "#3e3b38", "#a59680");
  el("circle", {cx: A.smithy.x + 8, cy: A.smithy.y + A.smithy.h - 4, r: 3, fill: "#f08a3c"}, P);
  label(P, A.smithy.x + A.smithy.w / 2 + 6, A.smithy.y + A.smithy.h + 15, "smithy", 13);
  const usesMill = D.weeks.some(w => Object.values(w.where).some(ps => ps.some(p => p.startsWith("mill"))));
  building(P, A.mill, "#6a5640", "#b9a688");
  el("circle", {cx: A.mill.x - 4, cy: A.mill.y + 12, r: 10, fill: "none", stroke: "#5a4632", "stroke-width": 3}, P);
  label(P, A.mill.x + A.mill.w / 2, A.mill.y + A.mill.h + 15, usesMill ? "mill" : "mill (no miller in this run)", 13);
  G.crofts = el("g", {}, C);
  el("rect", {x: A.away.x, y: A.away.y, width: A.away.w, height: A.away.h, rx: 10, fill: "#1f251ee6"}, P);
  label(P, A.away.x + 12, A.away.y + 22, "Away from Ashford", 15, "#ece6d6", "start");
  G.awayLabels = el("g", {}, P);
  G.near = el("g", {}, C);
  const near = (D.neighbours || []).filter(n => !n.name.includes("Ashford")).slice(0, 7);
  const placed = [];
  near.forEach(nb => {
    const a = nb.bearing * Math.PI / 180, dx = Math.sin(a), dy = -Math.cos(a);
    const s = Math.min((W / 2 - 60) / Math.abs(dx || 1e-9), (H / 2 - 14) / Math.abs(dy || 1e-9));
    const text = `${nb.name.replace(/[\[\]]/g, "")} ${nb.km} km`, w = text.length * 6 + 16;
    let x = Math.max(w / 2 + 4, Math.min(W - w / 2 - 4, W / 2 + dx * s)), y = H / 2 + dy * s;
    for (let n = 0; n < 12 && placed.some(q => Math.abs(q.x - x) < (q.w + w) / 2 + 4 && Math.abs(q.y - y) < 22); n++)
      if (Math.abs(dy) > Math.abs(dx)) x += dx >= 0 ? -(w / 2 + 10) : (w / 2 + 10); else y += dy >= 0 ? -24 : 24;
    placed.push({x, y, w});
    plate(G.near, x, y, text, 12);
  });
  if (near.length) plate(G.near, W / 2, H - 6, "edge labels: Domesday places at their real bearing and distance, not simulated", 11);
  plate(G.near, 150, 690, "Great Stour · scenery", 12);
  G.fog = el("g", {}, C);
  G.graves = el("g", {}, C);
  G.links = el("g", {}, C);
  G.people = el("g", {}, C);
  G.figs = {};
}

function drawSeason() {
  const mo = week().when.slice(0, 3), [ground, strip, crown] = SEASON[mo] || SEASON.Aug;
  G.ground.setAttribute("fill", ground);
  G.trees.innerHTML = "";
  const rnd = (i, k) => { const x = Math.sin(i * 12.9898 + k * 78.233) * 43758.5453; return x - Math.floor(x); };
  let i = 0;
  for (let k = 0; k < 160; k++, i++) {             // western wood (scenery)
    const x = rnd(i, 1) * 420, y = rnd(i, 2) * 240;
    if (y > 240 - x * 0.45 || (x > 95 && x < 250 && y < 260 && Math.abs(x - (130 + y * 0.45)) < 30)) continue;
    tree(G.trees, x, y, 9 + rnd(i, 3) * 6, crown);
  }
  for (let k = 0; k < 70; k++, i++) {              // eastern wood (scenery)
    const x = 890 + rnd(i, 1) * 310, y = rnd(i, 2) * 150;
    if (y > 150 - (x < 960 ? 70 : 0)) continue;
    tree(G.trees, x, y, 9 + rnd(i, 3) * 6, crown);
  }
  plate(G.trees, 300, 120, "woodland · scenery", 12);
  plate(G.trees, 1040, 110, "woodland · scenery", 12);
  G.fields.innerHTML = "";
  for (const k in A) {
    const a = A[k];
    if (!a || !a.strip) continue;
    el("rect", {x: a.x, y: a.y, width: a.w, height: a.h, fill: strip, stroke: "#5b4a2e", "stroke-width": 1}, G.fields);
    for (let y = a.y + 8; y < a.y + a.h; y += 9) el("path", {d: `M${a.x + 2} ${y}H${a.x + a.w - 2}`, stroke: "#00000014", "stroke-width": 2}, G.fields);
    if (a.w > 30) {
      const head = everyone[a.h0.head];
      const t = label(G.fields, a.x + a.w / 2, a.y + a.h - 8, `${head ? short(head.name) : "—"} ${Math.round(a.h0.land)} acres`, 12, "#2a2216", "middle", 500);
      if (a.w < 70) { t.setAttribute("transform", `rotate(-90 ${a.x + a.w / 2 + 4} ${a.y + a.h - 8})`); t.setAttribute("text-anchor", "start"); }
    }
  }
  plate(G.fields, 620, 512, "the open fields: one strip per household, width by acres held", 12);
}

function houseState(h, m) {
  const ppl = h.members.length;
  return {hungry: ppl > 0 && h.food_pm < ppl, tools: h.conditions.some(c => c.kind === "tools_worn"),
    failing: h.conditions.some(c => c.kind === "house_failing"), debt: m.debts.some(d => d.debtor === h.id)};
}

function drawCrofts() {
  G.crofts.innerHTML = "";
  const m = snap();
  allHouses().forEach(h0 => {
    const a = A["house:" + h0.id];
    if (!a || !a.croft) return;
    const h = m.houses[h0.id] || h0, c = a.croft, st = houseState(h, m);
    const g = el("g", {class: "croft", tabindex: 0, role: "button", "aria-label": h.name}, G.crofts);
    el("rect", {x: c.x, y: c.y, width: c.w, height: c.h, rx: 3, fill: "#00000012", stroke: `hsl(${hues[h0.id]} 45% 30%)`, "stroke-width": 1.6, "stroke-dasharray": "5 2"}, g);
    el("rect", {x: c.x + c.w - Math.min(26, c.w * 0.4) - 4, y: c.y + 6, width: Math.min(26, c.w * 0.4), height: 18, fill: "#6e7e3f", rx: 2}, g);
    if (a !== A.hall) building(g, a, h.members.length ? `hsl(${hues[h0.id]} 30% 38%)` : "#5a5a52", h.members.length ? "#d4c29a" : "#9c968a", {broken: st.failing});
    else building(g, a, "#8a5a3c", "#cdb790", {rh: 18});
    const name = !h.members.length ? "empty" : /^dom:/.test(h.name) ? h.id.split(":").pop() : short(h.name.replace("'s household", ""));
    const fit = c.w < 56 ? name.slice(0, Math.max(3, Math.floor(c.w / 5.2))) : name;
    label(g, c.x + c.w / 2, c.y + c.h - 4, a === A.hall ? "the hall" : fit, c.w < 56 ? 9.5 : 11, "#1d2118", "middle", 700);
    const marks = [st.hungry && ["#d0573f", "food store below a month a head"], st.tools && ["#77736b", "ploughshare worn"],
      st.debt && ["#8e5fb5", "owes an unpaid debt"], st.failing && ["#6b4a26", "house failing"]].filter(Boolean);
    marks.forEach(([col, why], i) => {
      const d = el("circle", {cx: c.x + 7 + i * 10, cy: c.y + 8, r: 4, fill: col, stroke: "#161a15"}, g);
      el("title", {}, d).textContent = why;
    });
    el("title", {}, g).textContent = `${hname(h)}: ${h.members.length} living there, ${h.land} acres, food for ${h.food_pm} person-months` + (marks.length ? ". " + marks.map(x => x[1]).join(", ") : "");
    g.onclick = () => openHouse(h0.id);
    g.onkeydown = e => { if (e.key === "Enter") openHouse(h0.id); };
  });
}

function drawGraves() {
  G.graves.innerHTML = "";
  const dead = Object.values(snap().people).filter(p => !p.alive && p.died).sort((a, b) => a.id < b.id ? -1 : 1);
  dead.forEach((p, i) => {
    const x = A.churchyard.x + 12 + (i % 7) * 13, y = A.churchyard.y + 14 + Math.floor(i / 7) * 20;
    const g = el("g", {class: "person", tabindex: 0, role: "button", "aria-label": `${p.name}, died ${p.died}`}, G.graves);
    el("path", {d: `M${x - 4} ${y + 10}V${y}A4 4 0 0 1 ${x + 4} ${y}V${y + 10}Z`, fill: "#d6d1c2", stroke: "#4e5b39"}, g);
    el("title", {}, g).textContent = `${p.name}, died ${p.died} (${p.death_cause || "cause not given"})`;
    g.onclick = () => select(p.id);
  });
}

// where a person is at week index i (an errand to the smithy or the mill is a second place that week)
function placesAt(i, pid) {
  const w = D.weeks[i], m = monthOf[w.unit], p = m.people[pid];
  if (!p || !p.alive) return null;
  if (p.away && p.away !== "retinue") return ["away:" + p.away];
  const ps = w.where[pid];
  return ps && ps.length ? ps : ["house:" + p.household];
}

const slotCache = {};
function slot(place, pid, i) {
  const key = place + "|" + i;
  let order = slotCache[key];
  if (!order) {
    const m = monthOf[D.weeks[i].unit];
    order = slotCache[key] = Object.keys(m.people).filter(q => { const ps = placesAt(i, q); return ps && ps.includes(place); }).sort();
  }
  const k = Math.max(0, order.indexOf(pid));
  if (place.startsWith("away:")) {
    const row = Math.max(0, ["levy", "town", "greenwood", "fled", "retinue"].indexOf(place.slice(5)));
    return {x: A.away.x + 22 + (k % 9) * 17, y: A.away.y + 62 + row * 44};
  }
  const kind = place.split(":")[0];
  let a = kind === "house" || kind === "holding" ? A[place] : A[kind];
  if (!a) a = A["house:" + (monthOf[D.weeks[i].unit].people[pid] || {}).household] || A.church;
  if (a.strip) return {x: a.x + a.w / 2 + (k % 2 ? 5 : -5) * (a.w > 20 ? 1 : 0.4), y: a.y + 24 + k * 22};
  if (a.croft) {
    const c = a.croft, cols = Math.max(2, Math.floor((c.w - 10) / 13));
    return {x: c.x + 10 + (k % cols) * 13, y: c.y + c.h - 22 - Math.floor(k / cols) * 13};
  }
  const big = a === A.demesne || a === A.common;
  const cols = big ? Math.min(Math.floor((a.w - 30) / 22), Math.max(2, order.length)) : Math.max(2, Math.round(Math.sqrt(order.length * 1.6)));
  const cx = a.x + a.w / 2, cy = a === A.demesne ? a.y + 50 : a === A.common ? a.y + 60 : a.y + a.h + 26;
  return {x: cx + ((k % cols) - (cols - 1) / 2) * (big ? 22 : 15), y: cy + Math.floor(k / cols) * (big ? 24 : 17)};
}

function posAt(t, pid) {
  const i = Math.floor(t), f = t - i, now = placesAt(i, pid);
  if (!now) return null;
  const a = slot(now[0], pid, i), was = i > 0 ? placesAt(i - 1, pid) : null;
  let p = a;
  if (was) {
    const b = slot(was[was.length - 1], pid, i - 1), e = Math.min(1, f / 0.3), s = e * e * (3 - 2 * e);
    p = {x: b.x + (a.x - b.x) * s, y: b.y + (a.y - b.y) * s};
  }
  if (now.length > 1 && f > 0.55) {
    const c = slot(now[1], pid, i), e = Math.min(1, (f - 0.55) / 0.25), s = e * e * (3 - 2 * e);
    p = {x: a.x + (c.x - a.x) * s, y: a.y + (c.y - a.y) * s};
  }
  return p;
}

function figure(p) {
  const g = el("g", {class: "person", tabindex: 0, role: "button"}, G.people);
  const kid = p.age < 12, r = kid ? 4 : 5.5;
  el("ellipse", {cx: 2, cy: r + 6, rx: r + 1.5, ry: 2.2, fill: "#00000044"}, g);
  const body = el("path", {d: `M${-r} ${r + 5}Q0 ${-r} ${r} ${r + 5}Z`, fill: "#888", stroke: "#1b1d16", "stroke-width": 1}, g);
  el("circle", {cx: 0, cy: -2, r: kid ? 2.6 : 3.4, fill: "#e8cfa9", stroke: "#1b1d16", "stroke-width": 1}, g);
  const ring = el("circle", {cx: 0, cy: 2, r: 11, fill: "none", stroke: "#e0a83e", "stroke-width": 2.5, visibility: "hidden"}, g);
  const wound = el("path", {d: "M4 -9h5M6.5 -11.5v5", stroke: "#d0573f", "stroke-width": 2, visibility: "hidden"}, g);
  const tt = el("title", {}, g);
  g.onclick = () => select(p.id);
  g.onkeydown = e => { if (e.key === "Enter") select(p.id); };
  return {g, body, ring, wound, tt};
}

function beliefOf(p, news) {
  const i = p.beliefs.find(i => D.beliefs[i].news === news);
  return i === undefined ? null : D.beliefs[i];
}
const RUMCOL = {wrong: "#e0573c", right: "#6fb0e6", doubt: "#b9b4a4", none: "#3a3f38"};
function rumourState(p, news) {
  const b = beliefOf(p, news);
  return !b ? "none" : !b.accepted ? "doubt" : b.true ? "right" : "wrong";
}

function drawPeople() {
  if (!D) return;
  const i = Math.floor(T), m = snap(), seen = new Set();
  for (const pid in m.people) {
    const p = m.people[pid], pos = posAt(T, pid);
    if (!pos) continue;
    seen.add(pid);
    const f = G.figs[pid] || (G.figs[pid] = figure(p));
    f.g.style.display = "";
    f.g.setAttribute("transform", `translate(${pos.x.toFixed(1)} ${pos.y.toFixed(1)})`);
    f.body.setAttribute("fill", view === "rumour" ? RUMCOL[rumourState(p, rumour)] : `hsl(${hues[p.household] || 0} 55% ${p.sex === "f" ? 62 : 44}%)`);
    f.ring.setAttribute("visibility", (view === "person" && pid === sel) || (view === "house" && p.household === house) ? "visible" : "hidden");
    f.wound.setAttribute("visibility", p.conditions.some(c => c.kind === "wounded" || c.kind === "maimed") ? "visible" : "hidden");
    f.tt.textContent = `${p.name}, ${p.age}: ${doing(p, i)}`;
  }
  for (const pid in G.figs) if (!seen.has(pid)) G.figs[pid].g.style.display = "none";
  if (sel && G.figs[sel] && seen.has(sel)) G.people.appendChild(G.figs[sel].g);
  drawLinks();
  const rows = {};
  Object.values(m.people).forEach(p => { if (p.alive && p.away && p.away !== "retinue") rows[p.away] = (rows[p.away] || 0) + 1; });
  const sig = JSON.stringify(rows);
  if (G.awayLabels.dataset.sig !== sig) {
    G.awayLabels.dataset.sig = sig; G.awayLabels.innerHTML = "";
    ["levy", "town", "greenwood", "fled", "retinue"].forEach((k, r) => {
      if (rows[k]) label(G.awayLabels, A.away.x + 12, A.away.y + 48 + r * 44, `${AWAY[k] || k} (${rows[k]})`, 13, "#cfc9b6", "start", 500);
    });
    if (!Object.keys(rows).length) label(G.awayLabels, A.away.x + 12, A.away.y + 50, "nobody this month", 13, "#a9a693", "start", 500);
  }
}

function drawLinks() {
  G.links.innerHTML = "";
  const m = snap();
  if (view === "rumour") {                    // who told whom this month
    Object.values(m.people).forEach(p => {
      const b = beliefOf(p, rumour);
      if (!b || !b.from || b.when !== m.when) return;
      const a = posAt(T, b.from), c = posAt(T, p.id);
      if (a && c) el("path", {d: `M${a.x} ${a.y}L${c.x} ${c.y}`, stroke: b.true ? "#6fb0e6" : "#e0573c", "stroke-width": 1.4, "stroke-opacity": 0.8}, G.links);
    });
    return;
  }
  if (!sel || view !== "person") return;
  const me = posAt(T, sel);
  if (!me) return;
  rels(sel, m).slice(0, 8).forEach(r => {
    const o = posAt(T, r.other);
    if (!o) return;
    const bad = r.rivalry >= 0.3 || r.affection < -0.1;
    el("path", {d: `M${me.x} ${me.y}L${o.x} ${o.y}`, stroke: bad ? "#d0573f" : "#f3e3b0", "stroke-width": 1.2 + 2 * Math.max(Math.abs(r.affection), r.rivalry), "stroke-opacity": 0.75, "stroke-dasharray": bad ? "5 4" : ""}, G.links);
  });
}

const cam = {x: 0, y: 0, z: 1};
function camera() {
  let tx = 0, ty = 0, tz = 1;
  if (follow && sel && view === "person") {
    const p = posAt(T, sel);
    if (p) { tz = 2.2; tx = Math.max(0, Math.min(W - W / tz, p.x - W / tz / 2)); ty = Math.max(0, Math.min(H - H / tz, p.y - H / tz / 2)); }
  }
  const k = matchMedia("(prefers-reduced-motion: reduce)").matches ? 1 : 0.08;
  cam.x += (tx - cam.x) * k; cam.y += (ty - cam.y) * k; cam.z += (tz - cam.z) * k;
  G.camera.setAttribute("transform", `scale(${cam.z.toFixed(3)}) translate(${(-cam.x).toFixed(1)} ${(-cam.y).toFixed(1)})`);
}

// ---------------------------------------------------------------- reading a person

function doing(p, i) {
  if (!p.alive) return `died ${p.died}`;
  if (p.away && p.away !== "retinue") return AWAY[p.away] || p.away;
  const w = D.weeks[i], a = w.activity[p.id], un = w.unable[p.id], ps = w.where[p.id] || [];
  let s = a ? ACT[a] || a : un ? (un[0] === "wounded" ? "laid up with a wound" : "too ill to work") : p.age < 10 ? "a child at home" : "at home";
  const errand = ps.find(x => x === "smithy" || x === "mill");
  if (errand && a !== errand) s += errand === "smithy" ? ", then to the smith with the household's tools" : ", then to the mill with grain";
  return s;
}
function rels(pid, m) {
  return m.rels.filter(r => r.a === pid || r.b === pid).map(r => ({...r, other: r.a === pid ? r.b : r.a}))
    .sort((x, y) => (Math.abs(y.affection) + y.rivalry + Math.abs(y.trust - 0.5)) - (Math.abs(x.affection) + x.rivalry + Math.abs(x.trust - 0.5)));
}
function involves(r, pid) { return r.actor === pid || r.target === pid || (r.involved || []).includes(pid); }

function select(pid) { sel = pid; if (view !== "line") view = "person"; else lineRoot = pid; renderSide(); renderChron(); drawFog(); }
function openHouse(hid) { house = hid; view = "house"; renderSide(); }
function openRumour(news) { rumour = news; view = "rumour"; renderSide(); }

const bar = (l, v, lo = 0, hi = 1, neg = false) => {
  const mid = lo < 0, pct = mid ? Math.abs(v) / hi * 50 : (v - lo) / (hi - lo) * 100;
  return `<div class="row"><span>${esc(l)}</span><div class="bar ${neg || (mid && v < 0) ? "neg" : ""}"><i style="width:${Math.min(100, pct).toFixed(0)}%;${mid ? `left:${v < 0 ? (50 - pct).toFixed(0) : 50}%` : ""}"></i></div><span>${(+v).toFixed(2)}</span></div>`;
};
const who = id => id && everyone[id] ? `<button class="rec" data-who="${esc(id)}">${esc(everyone[id].name)}</button>`
  : id && D.names && D.names[id] ? `${esc(D.names[id])} <span class="src">(not in the village in this window)</span>` : esc(id || "");
const hlink = hid => {
  const h = snap().houses[hid] || allHouses().find(x => x.id === hid);
  return h ? `<button class="rec" data-house="${esc(hid)}">${esc(hname(h))}</button>` : `household ${esc(String(hid).split(":").pop())} <span class="src">(not in this window)</span>`;
};
const rlink = (id, text) => id && rec[id] ? `<button class="rec" data-rec="${esc(id)}">${esc(text || "record " + id)}</button>` : (id ? `<span class="src">${esc(rootText(id))}</span>` : "");
function rootText(id) {
  if (id.startsWith("roll:")) return "chance (" + id.slice(5) + ")";
  if (id === "start") return "the founding state";
  if (id.startsWith("fact:")) return "the shared economy (" + id.split(":")[1] + ")";
  if (id.startsWith("v:")) return "an earlier village record (" + id + "), not in this export";
  return "History Engine event " + id;
}

function renderSide() {
  if (!D) return;
  $("legend").style.display = view === "rumour" || (theirWorld && sel) ? "block" : "none";
  const top = view === "house" ? "person" : view === "rumour" ? "social" : view;
  document.querySelectorAll("nav.views [data-view]").forEach(b => b.setAttribute("aria-pressed", b.dataset.view === top));
  if (view === "house") return renderHouse();
  if (view === "rumour") return renderRumour();
  if (view === "social") return renderSocial();
  if (view === "case") return renderCase();
  if (view === "line") return renderLine();
  renderPerson();
}

function wire(root) {
  root.querySelectorAll("[data-rec]").forEach(b => b.onclick = () => openRec(b.dataset.rec));
  root.querySelectorAll("[data-who]").forEach(b => b.onclick = () => { if ($("dlg").open) $("dlg").close(); select(b.dataset.who); });
  root.querySelectorAll("[data-house]").forEach(b => b.onclick = () => { if ($("dlg").open) $("dlg").close(); openHouse(b.dataset.house); });
  root.querySelectorAll("[data-rumour]").forEach(b => b.onclick = () => { if ($("dlg").open) $("dlg").close(); openRumour(b.dataset.rumour); });
  root.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => { tab = b.dataset.tab; renderPerson(); });
  root.querySelectorAll("[data-about]").forEach(b => b.onclick = () => { if ($("dlg").open) $("dlg").close(); about = b.dataset.about; view = "social"; renderSide(); });
  root.querySelectorAll("[data-line]").forEach(b => b.onclick = () => { if ($("dlg").open) $("dlg").close(); lineRoot = b.dataset.line; if (everyone[lineRoot]) sel = lineRoot; view = "line"; renderSide(); drawFog(); });
  root.querySelectorAll("[data-case]").forEach(b => b.onclick = () => { if ($("dlg").open) $("dlg").close(); caseId = b.dataset.case; view = "case"; renderSide(); });
}

function renderPerson() {
  if (!sel) return;
  const m = snap(), p = m.people[sel] || everyone[sel], h = m.houses[p.household];
  $("pcard").innerHTML = `<p class="pname">${esc(p.name)}${p.alive ? ", " + p.age : ""}</p>
    <div class="psub">${esc(p.occupation)} · ${h ? hlink(h.id) : esc(p.household)} · <span class="tag">generated person</span></div>
    <div class="doing" id="doing"></div>
    <div class="tabs" role="tablist">${[["id", "Identity"], ["life", "Life"], ["mind", "Mind"], ["hist", "History"]]
      .map(([k, l]) => `<button role="tab" data-tab="${k}" aria-pressed="${tab === k}">${l}</button>`).join("")}</div>`;
  if (!p.alive) $("pcard").insertAdjacentHTML("beforeend", successorsHtml(p.id));
  renderNow();
  $("pane").innerHTML = ({id: paneId, life: paneLife, mind: paneMind, hist: paneHist})[tab](p, m);
  wire($("pcard")); wire($("pane"));
}

function renderNow() {
  if (view !== "person" || !sel || !$("doing")) return;
  const m = snap(), p = m.people[sel] || everyone[sel], i = Math.floor(T);
  $("doing").innerHTML = `<b>This week:</b> ${esc(doing(p, i))}.${p.goal && p.alive ? ` <span class="src">Wants: ${esc(p.goal)} (the engine's goal, set yearly)</span>` : ""}`;
}

function paneId(p, m) {
  const flags = Object.entries(p.flags).filter(([k, v]) => v && !k.includes(":") && !/^(summoned|summons)$/.test(k))
    .map(([k, v]) => `<span class="tag">${esc(k.replace(/_/g, " "))}${typeof v === "string" ? ": " + esc(D.news[v]?.short || v.replace(/^battle:/, "")) : ""}</span>`).join("");
  return `<p class="src">As the engine holds them at the end of ${esc(m.when)}. Born ${esc(p.born)}${p.incomer ? ", came from elsewhere" : ""}${p.role ? ", " + esc(p.role) : ""}.</p>
  ${!p.alive ? `<p><span class="tag bad">Died ${esc(p.died)}</span> ${esc(p.death_cause)}</p>` : ""}
  ${p.away ? `<p><span class="tag">${esc(AWAY[p.away] || p.away)}</span></p>` : ""}
  <h3>Circumstances</h3>${bar("health", p.health)}${bar("standing", p.standing)}${bar("stress", p.stress, 0, 1, true)}${bar("tiredness", p.fatigue, 0, 1, true)}
  ${p.conditions.map(c => `<div class="item"><span class="tag bad">${esc(c.kind)}</span> since ${esc(c.since)} · ${rlink(c.record, "why")}</div>`).join("")}
  ${flags ? `<h3>Marks of their life</h3>${flags}` : ""}
  <h3>Personality (tendencies; they drift with experience)</h3>${Object.entries(p.persona).map(([k, v]) => bar(k, v)).join("")}
  <h3>Skills</h3>${Object.entries(p.skills).map(([k, v]) => bar(k, v)).join("")}`;
}

function paneLife(p, m) {
  const h = m.houses[p.household];
  const fam = [];
  if (p.spouse) fam.push(["spouse", p.spouse]);
  p.parents.forEach(x => fam.push(["parent", x]));
  p.children.forEach(x => fam.push(["child", x]));
  const rs = rels(p.id, m);
  const friends = rs.filter(r => r.affection >= 0.25 && r.rivalry < 0.3);
  const foes = rs.filter(r => r.rivalry >= 0.25 || r.affection <= -0.1);
  const debts = h ? m.debts.filter(d => d.debtor === h.id || d.creditor === h.id) : [];
  const events = D.records.filter(r => r.kind === "life" && involves(r, p.id) && r.unit <= m.unit).reverse();
  const mems = p.memories.map(([i, wt]) => [D.memories[i], wt]).slice(0, 12);
  const relItem = r => `<div class="item">${who(r.other)} <span class="src">affection ${r.affection.toFixed(2)}, trust ${r.trust.toFixed(2)}${r.rivalry ? ", rivalry " + r.rivalry.toFixed(2) : ""}; last changed by ${esc(r.last)}</span></div>`;
  return `<h3>Family</h3>${fam.length ? fam.map(([k, x]) => `<div class="item"><span class="tag">${k}</span>${who(x)}${!(m.people[x] || everyone[x] || {}).alive ? ' <span class="tag bad">dead</span>' : ""}</div>`).join("") : `<p class="empty">No family in the village.</p>`}
  <h3>Friends (${friends.length})</h3>${friends.slice(0, 8).map(relItem).join("") || `<p class="empty">None above affection 0.25.</p>`}
  <h3>Rivals and enemies (${foes.length})</h3>${foes.slice(0, 8).map(relItem).join("") || `<p class="empty">None.</p>`}
  <p class="src">The engine keeps one value per pair for now: both people feel the same about each other.</p>
  <h3>Obligations</h3>${debts.length ? debts.map(d => `<div class="item">${d.debtor === h.id ? "Their household owes " + hlink(d.creditor) : hlink(d.debtor) + " owes their household"} ${d.amount_pm} person-months of food (${esc(d.kind)}${d.due ? ", due " + esc(d.due) : ""}) · ${rlink(d.record, "how it began")}</div>`).join("") : `<p class="empty">No unpaid debts either way.</p>`}
  <h3>Life events</h3>${events.length ? events.map(r => `<div class="item"><span class="src">${esc(r.when)}</span> ${esc(r.text)} ${rlink(r.id, "trace")}</div>`).join("") : `<p class="empty">None recorded in this window.</p>`}
  <h3>Strongest memories (they fade)</h3>${mems.map(([mm, wt]) => `<div class="item"><span class="tag ${/grievance|cheated|fear|grief|shame/.test(mm.kind) ? "bad" : /gratitude|love|pride|comrade/.test(mm.kind) ? "good" : ""}">${esc(mm.kind)}</span>${esc(mm.text)}${mm.about ? ` <span class="src">about ${who(mm.about)}</span>` : ""} <span class="src">${esc(mm.when)} · weight ${wt.toFixed(2)}</span> ${rlink(mm.record, "source")}</div>`).join("") || `<p class="empty">None.</p>`}`;
}

function sourceChain(b, m) {   // how the news reached them: teller, the teller's teller, ... back to its channel
  const out = [];
  let cur = b, d = 0;
  while (cur && cur.from && d < 6) {
    out.push(who(cur.from));
    const t = m.people[cur.from] || everyone[cur.from];
    cur = t ? beliefOf(t, b.news) : null; d++;
  }
  const first = cur ? (SRC[cur.source] || cur.source) : "";
  return out.length ? out.join(" ← ") + (first ? ` ← ${esc(first)}` : "") : esc(SRC[b.source] || b.source);
}

const KIND = {thief: "a thief", violent: "dangerous", cheat: "not to be trusted", generous: "generous"};
const OWN = {thief: "their own suspicion", violent: "their own fear", cheat: "being cheated", generous: "their own gratitude"};
const viewSrc = (mm) => mm.kind.startsWith("heard_") ? `heard it said (${esc(mm.text)})` : `own memory: ${esc(mm.text)}`;
function truthNote(html) { return truth ? `<div class="truth"><b class="t">THE ENGINE'S TRUTH, WHICH THEY DO NOT KNOW</b>${html}</div>` : ""; }

function paneMind(p, m) {
  // Only what this person holds: their views of others, the news that reached them and how sure they are.
  // The engine's truth appears only when the reality layer is switched on, and is marked as such.
  const views = (p.views || []).map(([ab, kind, st, mi]) => ({ab, kind, st, mm: D.memories[mi]})).sort((a, b) => b.st - a.st);
  const heard = (p.beliefs || []).map(i => D.beliefs[i]).sort((a, b) => (D.news[b.news]?.unit || 0) - (D.news[a.news]?.unit || 0));
  const secrets = (m.truth || {})[p.id] || {};
  const happened = Object.values(D.news).filter(n => n.unit <= m.unit);
  const unheard = happened.filter(n => !heard.some(b => b.news === n.id));
  return `<p class="src">What ${esc(short(p.name))} holds at the end of ${esc(m.when)}: only what they saw, were told or worked out. Switch on “Show the engine's truth” to compare it with what happened.</p>
  <h3>What ${esc(short(p.name))} thinks of others (${views.length})</h3>
  ${views.map(v => `<div class="item">Thinks ${who(v.ab)} ${everyone[v.ab] || (D.names || {})[v.ab] ? "is" : "are"} <b>${esc(KIND[v.kind] || v.kind)}</b> <span class="src">strength ${v.st.toFixed(2)} · ${viewSrc(v.mm)}, ${esc(v.mm.when)}</span> ${rlink(v.mm.record, "where it came from")}
    ${truth && v.kind === "thief" ? truthNote(viewTruth(v, m)) : ""}</div>`).join("") || `<p class="empty">No settled view of anyone (none stronger than 0.1).</p>`}
  <h3>News ${esc(short(p.name))} has heard (${heard.length})</h3>
  ${heard.map(b => `<div class="item"><span class="tag ${b.accepted ? "blue" : ""}">${b.accepted ? "believes" : "heard, doubts it"}</span>${esc(b.text)}
    <div class="src">confidence ${b.confidence} · ${esc(b.when)} · via ${sourceChain(b, m)}</div>
    ${truthNote(`${b.true ? "This version is right." : "This version is wrong."} What happened: ${esc(D.news[b.news]?.text || "")}${D.news[b.news]?.rumour ? ` <button class="rec" data-rumour="${esc(b.news)}">follow this report</button>` : ""}`)}</div>`).join("") || `<p class="empty">No news has reached them.</p>`}
  ${truth ? truthNote(`${unheard.length} event${unheard.length === 1 ? "" : "s"} in the realm by ${esc(m.when)} ${unheard.length === 1 ? "has" : "have"} not reached ${esc(short(p.name))}.`
    + (Object.keys(secrets).length ? `<br>Their own secrets: ${Object.entries(secrets).map(([k, x]) => `${esc(human(k))}${x.with ? " (" + who(x.with) + ")" : ""} since ${esc(x.since)} ${rlink(x.record, "record")}`).join("; ")}` : "")
    + (p.memories.some(([i]) => !D.memories[i].true) ? `<br>Remembers as true, but it is not: ${p.memories.filter(([i]) => !D.memories[i].true).map(([i]) => esc(D.memories[i].text)).join("; ")}` : "")) : ""}`;
}

function viewTruth(v, m) {     // what the engine knows about a view: is the one they suspect really guilty of something?
  const sec = (m.truth || {})[v.ab] || {};
  const p = m.people[v.ab] || everyone[v.ab];
  if (v.kind === "thief") {
    const thefts = D.records.filter(r => r.action === "steal" && r.actor === v.ab && r.unit <= m.unit);
    const conv = p && p.flags && p.flags.thief;
    return thefts.length ? `${esc(short(nameOf(v.ab)))} did steal: ${thefts.map(r => rlink(r.id, r.when)).join(", ")}.`
      : sec.theft ? `${esc(short(nameOf(v.ab)))} holds a hidden theft from before this window.`
      : conv ? `${esc(short(nameOf(v.ab)))} was once found guilty by the court, but no theft by them is in this export.`
      : `No theft by ${esc(short(nameOf(v.ab)))} is in this export, and they hold no hidden theft: as far as the engine knows, this view is wrong.`;
  }
  return `The engine has no truth value for “${esc(KIND[v.kind] || v.kind)}”; it rests on the memory shown.`;
}

function paneHist(p, m) {
  const upto = D.records.filter(r => r.unit <= m.unit);
  const mine = upto.filter(r => r.actor === p.id && r.kind === "decision").reverse();
  const toThem = upto.filter(r => r.actor !== p.id && involves(r, p.id)).reverse();
  const caused = [];
  upto.filter(r => r.actor === p.id).forEach(r => (D.ledger[r.id] || []).forEach(e => {
    const other = e.person && e.person !== p.id ? e.person : e.a && e.b ? (e.a === p.id ? e.b : e.b === p.id ? e.a : null) : null;
    if (other) caused.push([r, e, other]);
  }));
  return `<h3>Decisions (${mine.length})</h3>${mine.map(r => `<div class="item"><span class="src">${esc(r.when)}</span> ${esc(r.text)}
      ${r.why ? `<div class="src">Why: ${esc(r.why)}</div>` : ""}${r.response ? `<div class="src">Response: ${esc(r.response)}</div>` : ""}${r.outcome ? `<div class="src">Outcome: ${esc(r.outcome)}</div>` : ""} ${rlink(r.id, "trace")}</div>`).join("") || `<p class="empty">None recorded.</p>`}
  <h3>What happened to them (${toThem.length})</h3>${toThem.map(r => `<div class="item"><span class="src">${esc(r.when)}</span> ${esc(r.text)} ${rlink(r.id, "trace")}</div>`).join("") || `<p class="empty">None recorded.</p>`}
  <h3>Consequences for others (${caused.length})</h3><p class="src">Changes the engine's consequence ledger made to other people because of ${esc(short(p.name))}'s own records.</p>
  ${caused.slice(-30).reverse().map(([r, e, o]) => `<div class="item">${who(o)}: ${esc(String(e.what || e.kind).replace(/_/g, " "))}${e.old !== undefined && e.new !== undefined ? ` ${esc(e.old)} → ${esc(e.new)}` : ""} <span class="src">${esc(r.when)}</span> ${rlink(r.id, "because")}</div>`).join("") || `<p class="empty">None recorded.</p>`}`;
}

function renderHouse() {
  const m = snap(), h = m.houses[house] || allHouses().find(x => x.id === house), st = houseState(h, m);
  const members = Object.values(m.people).filter(p => p.household === house);
  const i = Math.floor(T);
  $("pcard").innerHTML = `<p class="pname">${esc(hname(h))}</p><div class="psub">${esc(h.class)} · ${h.members.length} living there · a household of the shared economy</div>
    <div class="doing">${[st.hungry && "Food store below a month a head.", st.debt && "Owes an unpaid debt.", st.tools && "Ploughshare worn.", st.failing && "House failing."].filter(Boolean).join(" ") || "No open troubles."}</div>`;
  const debts = m.debts.filter(d => d.debtor === h.id || d.creditor === h.id);
  const recs = D.records.filter(r => r.unit >= D.months[1].unit && r.unit <= m.unit && members.some(p => involves(r, p.id)) && r.category !== "everyday").reverse();
  $("pane").innerHTML = `<p class="src">At the end of ${esc(m.when)}.</p>
    <div class="item">${h.land} acres · ${h.animals} animals · food for <b>${h.food_pm}</b> person-months · silver worth ${h.silver_pm} person-months · tools ${h.tools}</div>
    ${h.conditions.map(c => `<div class="item"><span class="tag bad">${esc(c.kind.replace(/_/g, " "))}</span> since ${esc(c.since)} ${rlink(c.record, "why")}</div>`).join("")}
    <h3>People</h3>${members.map(p => `<div class="item">${who(p.id)}${p.alive ? ", " + p.age : ""} <span class="src">${esc(p.occupation)} · ${esc(doing(p, i))}</span></div>`).join("")}
    <h3>Debts</h3>${debts.map(d => `<div class="item">${d.debtor === h.id ? "Owes " + hlink(d.creditor) : hlink(d.debtor) + " owes them"} ${d.amount_pm} person-months (${esc(d.kind)}) ${rlink(d.record, "how it began")}</div>`).join("") || `<p class="empty">None.</p>`}
    <h3>What has happened to this household</h3>${recs.map(r => `<div class="item"><span class="src">${esc(r.when)}</span> ${esc(r.text)} ${rlink(r.id, "trace")}</div>`).join("") || `<p class="empty">Nothing recorded in this window.</p>`}`;
  wire($("pane"));
}

function renderRumour() {
  const n = D.news[rumour], m = snap();
  const counts = D.months.slice(1).map(mm => {
    const c = {wrong: 0, right: 0, doubt: 0, none: 0};
    Object.values(mm.people).filter(p => p.alive).forEach(p => c[rumourState(p, rumour)]++);
    return [mm, c];
  });
  const now = counts.find(([mm]) => mm.unit === m.unit) || counts[0];
  const tellers = {};
  Object.values(m.people).forEach(p => { const b = beliefOf(p, rumour); if (b && b.from) tellers[b.from] = (tellers[b.from] || 0) + 1; });
  const top = Object.entries(tellers).sort((a, b) => b[1] - a[1]).slice(0, 6);
  $("legend").innerHTML = `<b>${esc(n.short || n.text)}</b><br>${[["wrong", "believes the wrong version"], ["right", "believes what happened"], ["doubt", "heard it, did not believe"], ["none", "has not heard"]]
    .map(([k, l]) => `<span class="sw" style="background:${RUMCOL[k]}"></span>${l} (${now[1][k]})`).join("<br>")}<br><span class="src">Lines: who told whom this month.</span>`;
  $("pcard").innerHTML = `<p class="pname">Following a report</p><div class="doing"><b>What happened:</b> ${esc(n.text)} <span class="src">(${esc(n.status)} history, ${esc(n.happened)}; reached the village by ${esc(SRC[n.channel] || n.channel)} in ${esc(n.arrives)})</span></div>
    ${n.rumour ? `<div class="doing"><b>The wrong version going round:</b> “${esc(n.rumour)}”</div>` : ""}
    <div class="tabs"><button id="leave">Back to the person</button></div>`;
  $("pane").innerHTML = `<h3>How belief spread, month by month (living residents)</h3>
    ${counts.map(([mm, c]) => { const t = c.wrong + c.right + c.doubt + c.none || 1; return `<div class="row"><span>${esc(mm.when)}</span><div class="spread">${["wrong", "right", "doubt", "none"].map(k => `<i style="width:${(c[k] / t * 100).toFixed(1)}%;background:${RUMCOL[k]}"></i>`).join("")}</div><span>${c.wrong}</span></div>`; }).join("")}
    <p class="src">Red: believes the wrong version. Blue: believes what happened. Grey: heard it, did not believe. Dark: has not heard. The number is the wrong believers.</p>
    <h3>Who passed it on most (by ${esc(m.when)})</h3>${top.map(([id, k]) => `<div class="item">${who(id)} told ${k}</div>`).join("") || `<p class="empty">Nobody has passed it on yet.</p>`}
    <p>${rlink(n.record, "The record of the event")}</p>`;
  $("leave").onclick = () => { view = "person"; renderSide(); };
  wire($("pane"));
}

// ---------------------------------------------------------------- the social world: views of each other, word passed on, households

function opinions(m, filt) {        // every living person's views this month, flattened
  const out = [];
  Object.values(m.people).forEach(p => { if (p.alive) (p.views || []).forEach(([ab, kind, st, mi]) => { if (!filt || filt(ab, kind)) out.push({by: p.id, ab, kind, st, mm: D.memories[mi]}); }); });
  return out;
}
function prevMonth(m) { const i = D.months.indexOf(m); return i > 0 ? D.months[i - 1] : null; }

function renderSocial() {
  if (about) return renderAbout();
  const m = snap(), ops = opinions(m), agg = {};
  ops.forEach(o => { const k = o.ab + "|" + o.kind; (agg[k] = agg[k] || {ab: o.ab, kind: o.kind, n: 0, own: 0, sum: 0}); agg[k].n++; agg[k].sum += o.st; if (!o.mm.kind.startsWith("heard_")) agg[k].own++; });
  const rows = Object.values(agg).sort((a, b) => b.n - a.n || b.sum - a.sum);
  const tells = (D.tellings || []).filter(t => t.unit === m.unit);
  const hh = {};                       // households: closeness and strain across the people in them
  const home = id => (m.people[id] || {}).household;
  m.rels.forEach(r => {
    const a = home(r.a), b = home(r.b);
    if (!a || !b || a === b) return;
    const k = a < b ? a + "|" + b : b + "|" + a;
    const x = hh[k] = hh[k] || {a: a < b ? a : b, b: a < b ? b : a, aff: 0, n: 0, riv: 0};
    x.aff += r.affection; x.n++; x.riv = Math.max(x.riv, r.rivalry);
  });
  const pairs = Object.values(hh).map(x => ({...x, aff: x.aff / x.n}));
  const strained = pairs.filter(x => x.riv >= 0.3 || x.aff < -0.1).sort((a, b) => (b.riv - b.aff) - (a.riv - a.aff)).slice(0, 6);
  const close = pairs.filter(x => x.aff >= 0.3).sort((a, b) => b.aff - a.aff).slice(0, 6);
  const accuse = D.records.filter(r => r.unit <= m.unit && r.unit >= D.months[1].unit && /robbed|suspicion|gossip|accuse/.test(r.situation || "")).reverse();
  $("pcard").innerHTML = `<p class="pname">The social world</p><div class="psub">${esc(m.when)} · what people think of each other, what they pass on, and how households stand</div>
    <div class="doing">Each view below belongs to one person and rests on their own memory or on something they were told. Two neighbours can think differently of the same man.</div>`;
  $("pane").innerHTML = `<h3>Reputations: who is thought what of, and by how many</h3>
    ${rows.slice(0, 14).map(r => `<div class="item"><button class="rec" data-about="${esc(r.ab)}">${esc(nameOf(r.ab))}</button> is thought <b>${esc(KIND[r.kind] || r.kind)}</b> by ${r.n} ${r.n === 1 ? "person" : "people"} <span class="src">(${r.own} from what they saw or suffered, ${r.n - r.own} from hearsay; mean strength ${(r.sum / r.n).toFixed(2)})</span></div>`).join("") || `<p class="empty">Nobody holds a view of anyone this month.</p>`}
    <h3>Word passed on this month (${tells.length})</h3>
    ${tells.slice(0, 20).map(t => `<div class="item">${who(t.teller)} → ${who(t.listener)}: ${who(t.about)} is ${esc(KIND[t.kind] || t.kind)} <span class="src">taken at ${t.weight}</span> ${rlink(t.record, "where the teller's view came from")}</div>`).join("") || `<p class="empty">Nobody passed on a view of anyone this month.</p>`}
    <h3>Thefts, suspicion and the court (to ${esc(m.when)})</h3>
    ${accuse.map(r => `<div class="item"><span class="src">${esc(r.when)}</span> ${esc(r.text)} ${rlink(r.id, "trace")}</div>`).join("") || `<p class="empty">None in this window yet.</p>`}
    <h3>Most strained households</h3>${strained.map(x => `<div class="item">${hlink(x.a)} and ${hlink(x.b)} <span class="src">mean affection ${x.aff.toFixed(2)}, worst rivalry ${x.riv.toFixed(2)} across ${x.n} pairs</span></div>`).join("") || `<p class="empty">None.</p>`}
    <h3>Closest households</h3>${close.map(x => `<div class="item">${hlink(x.a)} and ${hlink(x.b)} <span class="src">mean affection ${x.aff.toFixed(2)} across ${x.n} pairs</span></div>`).join("") || `<p class="empty">None.</p>`}
    <p class="src">Household figures average the engine's relationship values between their members. The engine keeps one value per pair, so both sides feel the same.</p>
    ${Object.values(D.news).some(n => n.rumour) ? `<h3>Reports from outside</h3>${Object.values(D.news).filter(n => n.rumour && n.unit <= m.unit).map(n => `<div class="item"><button class="rec" data-rumour="${esc(n.id)}">${esc(n.short || n.text)}</button></div>`).join("")}` : ""}`;
  wire($("pane"));
}

function renderAbout() {             // what the village thinks of one person, and where each view came from
  const m = snap(), pm = prevMonth(m), ops = opinions(m, ab => ab === about).sort((a, b) => b.st - a.st);
  const before = pm ? new Set(opinions(pm, ab => ab === about).map(o => o.by + "|" + o.kind)) : new Set();
  const tells = (D.tellings || []).filter(t => t.about === about && t.unit <= m.unit);
  const p = m.people[about] || everyone[about];
  $("pcard").innerHTML = `<p class="pname">What the village thinks of ${esc(nameOf(about))}</p>
    <div class="psub">${esc(m.when)} · ${ops.length} ${ops.length === 1 ? "person holds" : "people hold"} a view · ${who(about)} (their own panel)</div>
    <div class="tabs"><button id="leave">All of the social world</button></div>`;
  const kinds = [...new Set(ops.map(o => o.kind))];
  $("pane").innerHTML = kinds.map(k => `<h3>Think ${esc(nameOf(about))} is ${esc(KIND[k] || k)} (${ops.filter(o => o.kind === k).length})</h3>` +
      ops.filter(o => o.kind === k).map(o => `<div class="item">${who(o.by)} <span class="src">strength ${o.st.toFixed(2)} · ${viewSrc(o.mm)}, ${esc(o.mm.when)}</span>${!before.has(o.by + "|" + o.kind) && pm ? ' <span class="tag good">new this month</span>' : ""} ${rlink(o.mm.record, "source")}</div>`).join("")).join("")
    + (ops.length ? "" : `<p class="empty">Nobody holds a view of them this month.</p>`)
    + `<h3>Said about them (${tells.length})</h3>${tells.slice(-20).reverse().map(t => `<div class="item"><span class="src">${esc(t.when)}</span> ${who(t.teller)} told ${who(t.listener)} they are ${esc(KIND[t.kind] || t.kind)} <span class="src">taken at ${t.weight}</span></div>`).join("") || `<p class="empty">Nothing said about them in this window.</p>`}`
    + truthNote(kinds.includes("thief") || !kinds.length ? viewTruth({ab: about, kind: "thief"}, m) : viewTruth({ab: about, kind: kinds[0]}, m));
  $("leave").onclick = () => { about = null; renderSide(); };
  wire($("pane")); wire($("pcard"));
}

// ---------------------------------------------------------------- reality and belief: a disputed event from three sides

let _cases = null;
function cases() {               // every theft in the window, with everything that cites it
  if (_cases) return _cases;
  const start = D.months[1].unit, end = D.months[D.months.length - 1].unit;
  _cases = D.records.filter(r => r.action === "steal" && r.unit >= start && r.unit <= end).map(r => {
    const desc = [], seen = new Set([r.id]);
    const walk = (x, d) => (kids[x] || []).forEach(c => { if (seen.has(c) || d > 5) return; seen.add(c); desc.push(c); walk(c, d + 1); });
    walk(r.id, 0);
    const acts = desc.map(id => rec[id]).filter(x => x.kind === "decision" && x.situation === "robbed");
    const caught = /is caught/.test(r.text);
    return {id: r.id, r, desc, acts, caught, title: r.text.split(". ").slice(1, 2).join("") + (caught ? " (caught)" : acts.length ? " (unseen; " + acts.map(a => human(a.action)).join(", ") + ")" : " (unseen)")};
  }).sort((a, b) => (b.acts.length - a.acts.length) || (a.r.unit - b.r.unit));
  return _cases;
}

function renderCase() {
  const cs = cases();
  if (!cs.length) {
    $("pcard").innerHTML = `<p class="pname">Reality and belief</p><div class="doing">No theft happens in this window. Try the 1103 to 1104 window, or follow a report from outside in the social world.</div>`;
    $("pane").innerHTML = ""; return;
  }
  const c = cs.find(x => x.id === caseId) || cs[0]; caseId = c.id;
  const m = snap(), r = c.r, thief = r.actor;
  const victimRec = c.acts[0];
  const victim = victimRec ? victimRec.actor : r.target;
  // knowledge: memories that rest on the theft record, in any month of the window
  const know = new Map(), src = new Set([r.id, ...c.desc]);   // memories resting on the theft or on what followed it
  D.months.filter(mm => mm.unit <= m.unit).forEach(mm => Object.values(mm.people).forEach(p => (p.memories || []).forEach(([i]) => {
    const x = D.memories[i];
    if (x.record === r.id || (src.has(x.record) && /saw_near_store|suspects|^thief$/.test(x.kind))) know.set(p.id + "|" + i, {who: p.id, mm: x});
  })));
  const suspects = new Set([thief, ...[...know.values()].map(k => k.mm.about).filter(Boolean), ...c.acts.map(a => a.target).filter(Boolean)]);
  const ops = opinions(m, (ab, k) => k === "thief" && suspects.has(ab));
  const pm = D.months.find(mm => mm.unit === r.unit - 1) || D.months[0];
  const was = new Set(opinions(pm, (ab, k) => k === "thief" && suspects.has(ab)).map(o => o.by + "|" + o.ab));
  const changed = ops.filter(o => !was.has(o.by + "|" + o.ab));
  const repeat = (D.tellings || []).filter(t => t.kind === "thief" && suspects.has(t.about) && t.unit >= r.unit && t.unit <= m.unit);
  const shown = c.desc.filter(id => rec[id].unit <= m.unit || rec[id].later);
  const gains = [], losses = [];
  [r.id, ...c.desc].forEach(id => (D.ledger[id] || []).forEach(e => {
    if (e.kind === "transfer" || (e.from && e.to)) { if (e.to) gains.push([id, e]); if (e.from) losses.push([id, e]); }
    else if (e.kind === "person" && e.what === "standing" && e.new !== undefined) (e.new >= e.old ? gains : losses).push([id, e]);
    else if (e.kind === "memory" && /grievance|shame|cheated/.test(e.what || "")) losses.push([id, e]);
    else if (e.kind === "relationship" && e.new < e.old) losses.push([id, e]);
  }));
  const tested = [r.id, ...c.desc].filter(id => D.tested && D.tested[id]);
  const st = id => cfOf(id);
  $("pcard").innerHTML = `<p class="pname">Reality and belief</p>
    <div class="psub">A theft, seen from three sides, then what came of it · ${esc(m.when)}</div>
    <label class="winpick" style="margin-top:8px"><span>Case</span><select id="casepick">${cs.map(x => `<option value="${esc(x.id)}" ${x.id === c.id ? "selected" : ""}>${esc(x.r.when)}: ${esc(x.title)}</option>`).join("")}</select></label>
    ${m.unit < r.unit ? `<div class="doing"><span class="tag">not yet</span> This happens in ${esc(r.when)}. <button id="jump">Go to ${esc(r.when)}</button></div>` : ""}`;
  $("casepick").onchange = e => { caseId = e.target.value; renderCase(); };
  if ($("jump")) $("jump").onclick = () => { stop(); setT(D.weeks.findIndex(w => w.unit === r.unit) + 3.3); weekChanged(); };
  const kn = [...know.values()];
  const SUSP = /saw_near_store|suspects|^thief$|heard_thief/;
  $("pane").innerHTML = `<div class="grid3">
      <div><b>REALITY (the engine's record)</b>${who(thief)} took from ${victim ? who(victim) + "'s" : "a neighbour's"} store by night, ${esc(r.when)}. ${c.caught ? "They were caught." : "Nobody saw it happen."} ${rlink(r.id, "record")}</div>
      <div><b>KNOWLEDGE (what people saw, suffered or concluded, to ${esc(m.when)})</b>${kn.length ? kn.map(k => `<div class="item">${who(k.who)} <span class="tag">${esc(human(k.mm.kind))}</span>“${esc(k.mm.text)}”${k.who === thief ? ' <span class="tag">the thief\'s own memory</span>' : SUSP.test(k.mm.kind) && k.mm.about ? (k.mm.about === thief ? ' <span class="tag good">points at the thief</span>' : ` <span class="tag bad">points at ${esc(short(nameOf(k.mm.about)))}, who is innocent of this</span>`) : ""}</div>`).join("") : "Nobody kept a memory of it."}</div>
      <div><b>BELIEF (who each person thinks did it, ${esc(m.when)})</b>${[...suspects].filter(x => x !== victim || x === thief).map(sid => { const n = ops.filter(o => o.ab === sid); return `<div class="item">${who(sid)} ${sid === thief ? '<span class="tag good">the thief</span>' : '<span class="tag bad">innocent of this</span>'} ${n.length} ${n.length === 1 ? "person thinks" : "people think"} them a thief${n.length ? ": " + n.slice(0, 8).map(o => esc(short(nameOf(o.by)))).join(", ") + (n.length > 8 ? "…" : "") : ""}</div>`; }).join("")}</div>
    </div>
    <p class="src">Knowledge lists every memory whose source is this theft. Belief counts each living person's own view (mind.reputation, the same reading their choices use), which can also rest on older memories or hearsay.</p>
    <h3>Who changed their view since the theft (${changed.length})</h3>
    ${changed.map(o => `<div class="item">${who(o.by)} now thinks ${who(o.ab)} a thief <span class="src">strength ${o.st.toFixed(2)} · ${viewSrc(o.mm)}</span> ${rlink(o.mm.record, "source")}</div>`).join("") || `<p class="empty">Nobody, by ${esc(m.when)}.</p>`}
    <h3>Who repeated it (${repeat.length})</h3>
    ${repeat.map(t => `<div class="item"><span class="src">${esc(t.when)}</span> ${who(t.teller)} told ${who(t.listener)} that ${who(t.about)} is a thief${t.about === thief ? "" : ' <span class="tag bad">wrong</span>'}</div>`).join("") || `<p class="empty">Nobody passed it on, by ${esc(m.when)}.</p>`}
    <h3>Who acted on it (${c.acts.length})</h3>
    ${c.acts.map(a => `<div class="item"><span class="src">${esc(a.when)}</span> ${esc(a.text)} ${chips(a.id)} ${rlink(a.id, "trace")}${a.why ? `<div class="src">Why: ${esc(a.why)}</div>` : ""}</div>`).join("") || `<p class="empty">No decision cites it.</p>`}
    <h3>Who suffered and who gained</h3>
    ${losses.map(([id, e]) => `<div class="item"><span class="tag bad">lost</span>${LEDGER_TEXT(e)} ${rlink(id, rec[id].when)}</div>`).join("")}
    ${gains.map(([id, e]) => `<div class="item"><span class="tag good">gained</span>${LEDGER_TEXT(e)} ${rlink(id, rec[id].when)}</div>`).join("")}
    ${losses.length + gains.length ? "" : `<p class="empty">The ledger records no gain or loss from it.</p>`}
    <h3>What followed, and whether it depended on this (${c.desc.length} records cite it)</h3>
    ${shown.slice(0, 30).map(id => `<div class="item"><span class="src">${esc(rec[id].when)}${rec[id].later ? " · after the window" : ""}</span> ${esc(rec[id].text)} ${chips(id)} ${rlink(id, "trace")}</div>`).join("") || `<p class="empty">Nothing cites it.</p>`}
    <p class="src">${tested.length ? "" : "No counterfactual run tested this theft or its consequences, so whether they depend on it is not known; the links above are recorded causes only."}</p>`;
  wire($("pane")); wire($("pcard"));
}

const LEDGER_TEXT = e => {
  if (e.from || e.to) return `${e.from ? hlink(e.from) : ""} → ${e.to ? hlink(e.to) : ""} ${esc(e.amount ?? "")} ${esc(human(e.note || e.what || "transfer"))}`;
  const w = e.person ? who(e.person) : e.a ? `${who(e.a)} and ${who(e.b)}` : e.household ? hlink(e.household) : esc(e.subject || "");
  return `${w}: ${esc(human(e.what || e.kind))}${e.about ? " about " + who(e.about) : ""}${e.old !== undefined && e.new !== undefined ? ` ${esc(e.old)} → ${esc(e.new)}` : e.weight !== undefined ? ` (weight ${e.weight})` : ""}`;
};

// ---------------------------------------------------------------- family lines across the whole run (lineage table)

const L = () => (D.lineage || {people: {}, records: {}});
const yr = u => u === null || u === undefined ? "" : String(Math.floor(u / 12));
const AWAYL = {town: "left for the towns", greenwood: "took to the greenwood", married_away: "married away", retinue: "went into the lord's retinue", levy: "with the fyrd"};
function lp(id) { return L().people[id]; }
function lifeSpan(q) { return `${yr(q.born)}–${q.died !== null && q.died !== undefined ? yr(q.died) : ""}`; }
function lineLink(id) { const q = lp(id); return q ? `<button class="rec" data-line="${esc(id)}">${esc(q.name)}</button>` : esc(nameOf(id)); }
function siblings(id) {
  const q = lp(id); if (!q || !q.parents.length) return [];
  return Object.entries(L().people).filter(([k, x]) => k !== id && x.parents.some(pp => q.parents.includes(pp))).map(([k]) => k);
}
function aliveAt(id, u) { const q = lp(id); return q && q.born <= u && (q.died === null || q.died === undefined || q.died > u); }
function successors(id) {   // who could carry the story on when someone dies: the viewer offers, the user picks
  const q = lp(id); if (!q || q.died === null || q.died === undefined) return [];
  const u = q.died, out = [], seen = new Set([id]);
  const add = (k, why) => { if (!seen.has(k) && aliveAt(k, u)) { seen.add(k); out.push([k, why]); } };
  const kids = q.children.filter(k => lp(k)).sort((a, b) => lp(a).born - lp(b).born);
  kids.forEach((k, i) => add(k, i === 0 || !out.some(o => /child/.test(o[1])) ? "eldest living child" : "child"));
  if (q.spouse) add(q.spouse, "spouse");
  siblings(id).sort((a, b) => lp(a).born - lp(b).born).forEach(k => add(k, "sibling"));
  const last = q.households[q.households.length - 1];
  if (last) Object.entries(L().people).filter(([k, x]) => x.households.some(h => h[0] === last[0] && h[2] > Math.floor(u / 12))).forEach(([k]) => add(k, "stayed on in their household"));
  return out;
}
function successorsHtml(id) {
  const q = lp(id), s = successors(id);
  if (!q) return "";
  return `<div class="doing"><b>${esc(q.name)} died in ${yr(q.died)}${q.cause ? " " + esc(q.cause) : ""}.</b> Carry the story on with:
    ${s.length ? s.slice(0, 8).map(([k, why]) => `<button class="rec" data-line="${esc(k)}">${esc(lp(k).name)}</button> <span class="src">(${esc(why)})</span>`).join(" · ") : `<span class="src">nobody: no child, spouse, sibling or household member outlived them. The line ends here.</span>`}</div>`;
}
function breakOf(q) {          // where the engine stops being able to follow someone
  if (q.away && q.away !== "retinue") return `${esc(AWAYL[q.away] || q.away)} in ${yr(q.away_since)}: the engine does not simulate life away from the village; it keeps only ${q.died !== null && q.died !== undefined ? "the date of their death" : "that they are still away"}, so the line cannot be traced further here`;
  return "";
}

function renderLine() {
  const root = lineRoot || sel, q = lp(root);
  if (!q) { $("pcard").innerHTML = `<p class="pname">Family line</p><p class="empty">Select a resident.</p>`; $("pane").innerHTML = ""; return; }
  const end = yr(L().end);
  const par = q.parents.filter(lp), grand = par.flatMap(x => lp(x).parents.filter(lp));
  const node = (id, d) => {
    const x = lp(id); if (!x) return "";
    const br = breakOf(x);
    const alive = x.died === null || x.died === undefined;
    return `<div class="chain" style="margin-left:${d * 14}px">${id === root ? `<b>${esc(x.name)}</b>` : lineLink(id)} <span class="src">${lifeSpan(x)}${alive ? (x.away ? "" : ` (alive in ${end})`) : ""}${x.cause && !alive ? ", " + esc(x.cause) : ""}</span>
      ${br ? `<span class="tag bad">line breaks</span><span class="src">${br}</span>` : ""}${x.incomer ? `<span class="tag">came from outside${x.arrived ? " " + yr(x.arrived) : ""}</span>` : ""}</div>` +
      (d < 4 ? x.children.map(k => node(k, d + 1)).join("") : x.children.length ? `<div class="chain src" style="margin-left:${(d + 1) * 14}px">…${x.children.length} more generation(s) below</div>` : "");
  };
  const recs = q.life.map(i => [i, L().records[i]]);
  if (renderLine.last !== root) { renderLine.last = root; $("pane").scrollTop = 0; }
  $("pcard").innerHTML = `<p class="pname">${esc(q.name)}'s family line</p>
    <div class="psub">The whole run, 1060 to ${esc(end)} · ${q.sex === "f" ? "woman" : "man"}, ${lifeSpan(q)} · ${who(root)}</div>
    ${q.died !== null && q.died !== undefined ? successorsHtml(root) : ""}`;
  $("pane").innerHTML = `<h3>Where they come from</h3>
    ${par.length ? par.map(x => `<div class="item"><span class="tag">parent</span>${lineLink(x)} <span class="src">${lifeSpan(lp(x))}</span></div>`).join("") + grand.map(x => `<div class="item"><span class="tag">grandparent</span>${lineLink(x)} <span class="src">${lifeSpan(lp(x))}</span></div>`).join("")
      : `<p class="empty">${q.incomer ? `Came from outside${q.arrived ? " in " + yr(q.arrived) : ""}. The engine does not record where from, or their family there${/ from [A-Z]/.test(q.name) ? " (the “from …” in the name is a byname only)" : ""}.` : "Founding generation: the run starts in 1060 with no earlier family."}</p>`}
    <h3>Households they lived in (the engine's yearly state after each harvest)</h3>
    ${q.households.map(([h, a, b]) => `<div class="item">${hlink(h)} <span class="src">${a}${b !== a ? "–" + b : ""}</span></div>`).join("") || `<p class="empty">None recorded.</p>`}
    ${breakOf(q) ? `<p><span class="tag bad">line breaks</span>${breakOf(q)}.</p>` : ""}
    <h3>Their life in the records (${recs.length})</h3>
    ${recs.map(([i, r]) => `<div class="item"><span class="src">${yr(r[0])}</span> ${esc(r[1])} ${rec[i] ? rlink(i, "trace") : ""}</div>`).join("") || `<p class="empty">No family records.</p>`}
    <h3>Descendants</h3>${q.children.length ? q.children.map(k => node(k, 0)).join("") : `<p class="empty">No children.</p>`}
    <p class="src">From the engine: births, deaths and causes, parents and children, the last spouse, leaving and arriving, households by year, and the records above (births, marriages, deaths, leaving, homecomings, inheritance, widowhood). Not in the engine yet: skills or know-how passed from parent to child (there is no teaching), debts inherited with a holding, captivity, and anyone's life after leaving the village.</p>`;
  wire($("pane")); wire($("pcard"));
}

// ---------------------------------------------------------------- the selected person's world: the map from their own record

const PLACEL = {demesne: "the lord's demesne", common: "the common", smithy: "the smithy", mill: "the mill", church: "the church", hall: "the hall", fields: "their fields"};
function placeName(k) {
  const [kind, ...rest] = k.split(":"), id = rest.join(":");
  if (kind === "house") return "the croft of " + hname(snap().houses[id] || allHouses().find(h => h.id === id) || {name: id, id});
  if (kind === "holding") return "the strips of " + hname(snap().houses[id] || allHouses().find(h => h.id === id) || {name: id, id});
  return PLACEL[kind] || human(kind);
}
function visited(pid) {        // places the engine put them in, week by week, up to now
  const out = {}, upto = Math.floor(T);
  for (let i = 0; i <= upto; i++) (placesAt(i, pid) || []).forEach(k => { out[k] = (out[k] || 0) + 1; });
  return out;
}
function areaOf(k) {
  const kind = k.split(":")[0];
  const a = kind === "house" || kind === "holding" ? A[k] : A[kind];
  if (!a) return null;
  return a.croft || a;
}
function drawFog() {
  if (!G.fog) return;
  G.fog.innerHTML = "";
  const on = theirWorld && sel && view !== "rumour";
  if (!on) { if (view !== "rumour") $("legend").style.display = "none"; return; }
  const vs = visited(sel), m = snap(), p = m.people[sel] || everyone[sel];
  const mask = el("mask", {id: "fogmask"}, G.fog);
  el("rect", {x: -600, y: -400, width: W + 1200, height: H + 800, fill: "white"}, mask);
  Object.keys(vs).forEach(k => { const a = areaOf(k); if (a) el("rect", {x: a.x - 6, y: a.y - 26, width: a.w + 12, height: a.h + 34, rx: 8, fill: "black"}, mask); });
  el("rect", {x: -600, y: -400, width: W + 1200, height: H + 800, fill: "#0d100cd9", mask: "url(#fogmask)"}, G.fog);
  Object.keys(vs).forEach(k => { const a = areaOf(k); if (a) el("rect", {x: a.x - 6, y: a.y - 26, width: a.w + 12, height: a.h + 34, rx: 8, fill: "none", stroke: "#e0a83e", "stroke-width": 2}, G.fog); });
  const away = [];                     // months they were away, and where (unnamed: the engine has no town names)
  D.months.filter(mm => mm.unit <= m.unit).forEach(mm => { const x = mm.people[sel]; if (x && x.away && !away.some(a => a[0] === x.away)) away.push([x.away, mm.when]); });
  const heard = (p.beliefs || []).map(i => D.beliefs[i]).filter(b => !/^(the fyrd is summoned)/i.test(D.news[b.news]?.short || ""));
  const fought = Object.entries(p.flags || {}).filter(([k, v]) => /^battle:|^fought/.test(k) || (typeof v === "string" && v.startsWith("battle:")));
  const top = Object.entries(vs).filter(([k]) => !k.startsWith("away:")).sort((a, b) => b[1] - a[1]);
  $("legend").style.display = "block";
  $("legend").innerHTML = `<b>${esc(short(p.name))}'s world, to ${esc(week().when)}</b>
    <div class="src">Lit: where the engine put them this window. Dark: no record of them there.</div>
    <div><span class="tag good">been there</span>${top.slice(0, 6).map(([k, n]) => `${esc(placeName(k))} (${n} wk)`).join("; ") || "nowhere yet"}${top.length > 6 ? `; ${top.length - 6} more` : ""}</div>
    ${away.length || fought.length ? `<div><span class="tag good">travelled</span>${away.map(([k, w]) => `${esc(AWAY[k] || human(k))} from ${esc(w)}`).join("; ")}${fought.length ? (away.length ? "; " : "") + fought.map(([k, v]) => esc(D.news[typeof v === "string" ? v : k]?.short || "a battle")).join("; ") : ""}${away.some(a => a[0] === "town") ? ' <span class="src">(the engine does not name the town)</span>' : ""}</div>` : ""}
    ${heard.length ? `<div><span class="tag blue">heard of</span>${heard.slice(0, 3).map(b => `${esc(D.news[b.news]?.short || b.text)} <span class="src">(${b.accepted ? "believes" : "doubts"}, via ${esc(SRC[b.source] || b.source)})</span>`).join("; ")}${heard.length > 3 ? `; and ${heard.length - 3} more (Mind tab)` : ""}</div>` : ""}
    <div class="src">Not in the engine yet: which places someone knows of, rough directions, routes, mistaken geography, where incomers came from. The edge place-names are the observer's map: nobody in the run is recorded as knowing them.</div>`;
}

// ---------------------------------------------------------------- evidence: kept as separate markers, never one score

function cfOf(id) {             // the counterfactual runs that bear on this record
  const T_ = D.tested || {};
  if (T_[id]) return {self: T_[id]};
  for (const k in T_) {
    if (T_[k].vanished_ids.includes(id)) return {gone: T_[k], by: k};
    if (T_[k].kept_ids.includes(id)) return {kept: T_[k], by: k};
  }
  return null;
}
function holders(id) {          // living people this month who hold a memory resting on this record
  const m = snap(); let n = 0;
  Object.values(m.people).forEach(p => { if (p.alive && (p.memories || []).some(([i]) => D.memories[i].record === id)) n++; });
  return n;
}
function chips(id) {
  const r = rec[id]; if (!r) return "";
  const out = [];
  out.push(`<span class="chip on" title="The engine produced this record">${r.kind === "world" ? "observed: " + esc(r.status) + " history" : "observed in the run"}</span>`);
  if (/ tells .* that /.test(r.text) || r.kind === "world" && Object.values(D.news).some(n => n.record === id)) out.push(`<span class="chip on" title="A claim passed between people">reported</span>`);
  const h = holders(id);
  if (h) out.push(`<span class="chip on" title="Living residents holding a memory that rests on this record, this month">held by ${h}</span>`);
  const real = r.cause.filter(c => rec[c] || !/^roll:|^start$/.test(c)).length;
  if (real || (kids[id] || []).length) out.push(`<span class="chip on" title="Explicit cause links in the records">causes ${real} · cited by ${(kids[id] || []).length}</span>`);
  const cf = cfOf(id);
  if (!cf) out.push(`<span class="chip" title="No counterfactual run tested this">counterfactual: untested</span>`);
  else if (cf.self) out.push(`<span class="chip ${cf.self.verdict === "supported" ? "cf" : "cfno"}" title="This choice was taken away in a second run">counterfactual: ${cf.self.vanished} of ${cf.self.linked} linked records vanish (${esc(cf.self.verdict)})</span>`);
  else if (cf.gone) out.push(`<span class="chip cf" title="Did not happen when ${esc(rec[cf.by]?.text || cf.by)} was taken away">counterfactual: did not happen without ${esc(human(cf.gone.action))} (${esc(rec[cf.by]?.when || "")}; background change ${(cf.gone.background * 100).toFixed(0)}%)</span>`);
  else out.push(`<span class="chip cfno" title="Still happened when ${esc(rec[cf.by]?.text || cf.by)} was taken away">counterfactual: happened anyway without ${esc(human(cf.kept.action))}</span>`);
  return `<span class="chips">${out.join("")}</span>`;
}

function cfBlock(id) {
  const cf = cfOf(id);
  if (!cf) return `<p class="src">No counterfactual run tested this record. The links above are recorded causes: the engine wrote them when it made the decision, but whether the later records depend on it has not been checked.</p>`;
  const t = cf.self || cf.gone || cf.kept, by = cf.by || id;
  return `<p>A second run of the engine took one choice away (${esc(human(t.action))} by ${who(rec[by]?.actor)} in ${esc(rec[by]?.when || "")}) and kept everything else the same, to ${esc(t.horizon)}.
    Of the ${t.linked} records that cite it (directly or through others), <b>${t.vanished}</b> did not happen. Records about people with no link to it changed at a background rate of ${(t.background * 100).toFixed(0)}% (${t.controls} records), so a single missing record can also be drift.
    Verdict for the linked records as a group: <b>${esc(t.verdict)}</b> <span class="src">(supported: at least half vanish and at least 30 points above background; weak: above background; not supported: no more than background)</span>.</p>
    ${cf.gone ? `<p>This record is one of those that did not happen.</p>` : cf.kept ? `<p>This record still happened: it does not depend on that choice, whatever its cause link says.</p>` : ""}`;
}

// ---------------------------------------------------------------- the chronicle: records, and summaries that only group and count them

const human = s => String(s || "").replace(/_/g, " ");
function buildStories() {
  const out = [], used = new Set(), start = D.months[1].unit;
  const win = D.records.filter(r => r.unit >= start);
  // 1) many people answering the same thing in the same month
  const groups = {};
  win.filter(r => r.kind === "decision" && r.cause.length === 1 && r.situation).forEach(r => {
    const k = r.cause[0] + "|" + r.situation + "|" + r.unit;
    (groups[k] = groups[k] || []).push(r);
  });
  Object.values(groups).filter(g => g.length >= 3).forEach(g => {
    const c = rec[g[0].cause[0]], acts = {};
    g.forEach(r => { acts[r.action] = (acts[r.action] || 0) + 1; used.add(r.id); });
    const first = g[0].text.split(". ")[0];
    out.push({unit: g[0].unit, kind: "story", title: first.includes(short(nameOf(g[0].actor))) ? (c ? c.text : human(g[0].situation)) : first + ".",
      body: `${g.length} people faced this. ` + Object.entries(acts).sort((a, b) => b[1] - a[1]).map(([a, n]) => `${n} chose to ${human(a)}`).join(", ") + ".",
      records: g.map(r => r.id), cause: c ? c.id : null, people: g.map(r => r.actor)});
  });
  // 2) a wrong version of the news spreading (counted from the monthly snapshots)
  Object.values(D.news).filter(n => n.rumour).forEach(n => {
    let before = 0;
    D.months.slice(1).forEach(mm => {
      const ps = Object.values(mm.people).filter(p => p.alive && rumourState(p, n.id) === "wrong");
      if (ps.length > before) out.push({unit: mm.unit, kind: "rumour", news: n.id, title: `A wrong report spreads: “${n.rumour}”`,
        body: `${ps.length - before} more ${ps.length - before === 1 ? "person now believes" : "people now believe"} it (${ps.length} in all). What happened: ${n.text}`,
        records: [n.record].filter(Boolean), people: ps.map(p => p.id)});
      before = ps.length;
    });
  });
  // 3) a household loses someone (death records and the household's state that month)
  D.months.slice(1).forEach(mm => {
    const dead = Object.values(mm.people).filter(p => !p.alive && p.died === mm.when);
    const byH = {};
    dead.forEach(p => (byH[p.household] = byH[p.household] || []).push(p));
    Object.entries(byH).forEach(([hid, ps]) => {
      const h = mm.houses[hid];
      const rs = win.filter(r => r.unit === mm.unit && r.kind === "life" && ps.some(p => involves(r, p.id))).map(r => r.id);
      const able = h ? h.members.filter(id => (mm.people[id]?.age || 0) >= 14).length : 0;
      const owes = mm.debts.filter(d => d.debtor === hid).reduce((s, d) => s + d.amount_pm, 0);
      out.push({unit: mm.unit, kind: "loss", house: hid, title: `${h && h.members.length ? hname(h) : "A household"} loses ${ps.map(p => short(p.name)).join(" and ")}`,
        body: `${ps.map(p => `${p.name} (${p.death_cause || "died"})`).join("; ")}. ${h && h.members.length ? `${h.members.length} still live there, ${able} aged 14 or more; food for ${h.food_pm} person-months${owes ? `; owes ${owes.toFixed(1)} person-months` : ""}.` : "No one is left in the household."}`,
        records: rs, people: ps.map(p => p.id).concat(h ? h.members : [])});
    });
  });
  // 4) every other record on its own
  win.filter(r => !used.has(r.id)).forEach(r => out.push({unit: r.unit, kind: "record", rec: r, records: [r.id], people: [r.actor, r.target, ...(r.involved || [])].filter(Boolean)}));
  const order = {rumour: 0, loss: 1, story: 2, record: 3};
  return out.sort((a, b) => a.unit - b.unit || order[a.kind] - order[b.kind]);
}

function kindTag(r) {
  if (r.kind === "world") return `<span class="k world">realm · ${esc(r.status)}</span>`;
  if (/falls in|dies|cut down/.test(r.text) && r.kind !== "decision") return `<span class="k death">${esc(r.category)}</span>`;
  return `<span class="k">${esc(r.category)}</span>`;
}

function renderChron() {
  if (!D) return;
  const u = snap().unit;
  const show = stories.filter(s => s.unit <= u && (everyday || s.kind !== "record" || s.rec.category !== "everyday")
    && (!onlySel || !sel || s.people.includes(sel)));
  const by = {};
  show.forEach(s => (by[s.unit] = by[s.unit] || []).push(s));
  const units = Object.keys(by).map(Number).sort((a, b) => b - a);
  $("chron").innerHTML = `<p class="src">Entries with a heading group and count engine records; open one to see the records it rests on.</p>` + (units.length ? units.map(un => `<div class="mon">${esc(monthOf[un]?.when || "")}${un === u ? " · this month" : ""}</div>` +
    by[un].map(s => {
      const hit = sel && s.people.includes(sel) ? "sel" : "";
      if (s.kind === "record") return `<button class="ev ${hit}" data-rec="${esc(s.rec.id)}">${kindTag(s.rec)}${esc(s.rec.text)}${chips(s.rec.id)}</button>`;
      return `<button class="ev ${hit}" data-story="${stories.indexOf(s)}"><span class="hl"><span class="k ${s.kind === "loss" ? "death" : "story"}">${s.kind === "rumour" ? "rumour" : s.kind === "loss" ? "household" : "village"}</span>${esc(s.title)}</span>${esc(s.body)}</button>`;
    }).join("")).join("") : `<p class="empty">Nothing recorded yet${onlySel ? " for this person" : ""}.</p>`);
  wire($("chron"));
  $("chron").querySelectorAll("[data-story]").forEach(b => b.onclick = () => openStory(stories[+b.dataset.story]));
}

function openStory(s) {
  if (s.kind === "rumour") openRumour(s.news);
  if (s.kind === "loss" && s.house) openHouse(s.house);
  $("dlgin").innerHTML = `<p class="src">${esc(monthOf[s.unit]?.when)} · summary written by the viewer from the records below</p><h2>${esc(s.title)}</h2><p>${esc(s.body)}</p>
    ${s.cause && rec[s.cause] ? `<h3>What they were answering</h3><div class="item">${esc(rec[s.cause].text)} ${rlink(s.cause, "trace")}</div>` : ""}
    <h3>The records (${s.records.length})</h3>${s.records.map(id => `<div class="item">${esc(rec[id]?.text || id)} ${rlink(id, "trace")}</div>`).join("") || `<p class="empty">No single record: counted from the month's state.</p>`}
    ${s.kind === "rumour" ? `<p class="src">The counts come from each resident's beliefs in that month's snapshot. The map now colours everyone by what they believe.</p>` : ""}`;
  wire($("dlgin"));
  if (!$("dlg").open) $("dlg").showModal();
}

const LEDGER = e => {
  const w = e.person ? who(e.person) : e.a ? `${who(e.a)} and ${who(e.b)}` : e.household ? hlink(e.household) : esc(e.subject || "");
  const ch = e.old !== undefined && e.new !== undefined ? ` ${esc(e.old)} → ${esc(e.new)}` : e.weight !== undefined ? ` (weight ${e.weight})` : e.kg !== undefined ? ` ${e.kg} kg` : "";
  return `<div class="item"><span class="tag">${esc(e.kind)}</span>${w}: ${esc(human(e.what || e.kind))}${e.about ? " about " + who(e.about) : ""}${ch}</div>`;
};

function openRec(id) {
  const r = rec[id];
  if (!r) return;
  const back = [], fwd = [];
  const walk = (x, d) => { if (d > 6) return; (rec[x]?.cause || []).forEach(c => { back.push([d, c]); if (rec[c]) walk(c, d + 1); }); };
  const ahead = (x, d, seen) => { if (d > 3) return; (kids[x] || []).forEach(c => { if (seen.has(c)) return; seen.add(c); fwd.push([d, c]); ahead(c, d + 1, seen); }); };
  walk(id, 0); ahead(id, 0, new Set());
  const opts = r.considered || [], mx = Math.max(1e-6, ...opts.map(o => Math.abs(o[1])));
  const line = ([d, c]) => `<div class="chain" style="margin-left:${6 + d * 14}px">${rec[c] ? `<span class="src">${esc(rec[c].when)}</span> ${esc(rec[c].text)} ${rlink(c, "open")}` : `<span class="src">root: ${esc(rootText(c))}</span>`}</div>`;
  $("dlgin").innerHTML = `<p class="src">${esc(r.when)} · ${esc(r.kind)} · ${esc(r.category)} · ${r.kind === "world" ? esc(r.status) + " history" : "generated"} · record ${esc(r.id)}</p>
  <h2>${esc(r.text)}</h2>
  ${r.why ? `<p><b>Why:</b> ${esc(r.why)}</p>` : ""}
  ${opts.length ? `<h3>Options weighed</h3>${opts.map(([a, s]) => `<div class="row"><span>${esc(human(a))}</span><div class="bar ${s < 0 ? "neg" : ""}"><i style="width:${(Math.abs(s) / mx * 100).toFixed(0)}%"></i></div><span>${(+s).toFixed(2)}</span></div>`).join("")}` : ""}
  ${r.not_taken ? `<p class="src">Closest option passed over: ${esc(r.not_taken)}</p>` : ""}
  ${r.response ? `<p><b>The other's response:</b> ${esc(r.response)}${r.response_why ? ` <span class="src">${esc(r.response_why)}</span>` : ""}</p>` : ""}
  ${r.outcome ? `<p><b>Outcome:</b> ${esc(r.outcome)}</p>` : ""}
  ${(r.involved || []).length ? `<p class="src">People involved: ${r.involved.map(who).join(", ")}</p>` : ""}
  <h3>Evidence</h3>${chips(id)}
  <h3>Because (the records this one cites, followed back)</h3>${back.length ? back.map(line).join("") : `<p class="empty">No causes recorded.</p>`}
  <h3>What it changed (consequence ledger)</h3>${(D.ledger[id] || []).map(LEDGER).join("") || `<p class="empty">No ledger entries for this record.</p>`}
  <h3>What followed (records that cite this one, followed to ${esc(D.meta.horizon || D.meta.end)})</h3>${fwd.length ? fwd.slice(0, 60).map(line).join("") + (fwd.length > 60 ? `<p class="src">…and ${fwd.length - 60} more.</p>` : "") : `<p class="empty">Nothing in this export cites it.</p>`}
  <h3>Would it have happened anyway?</h3>${cfBlock(id)}`;
  wire($("dlgin"));
  if (!$("dlg").open) $("dlg").showModal();
}
}
