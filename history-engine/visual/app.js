// The Living Village viewer. A window into a history-engine village run: everything drawn here comes from
// the export written by `python -m history_engine.people.visual` (data.json beside this page). Nothing is
// simulated in the browser; the only things this page decides are where inside a place a figure stands,
// how a figure walks between two places, and the scenery.
{
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const NS = "http://www.w3.org/2000/svg";
const W = 1200, H = 760;

const ACT = {fields: "working the household's fields", demesne: "doing week-work on the lord's demesne",
  animals: "tending the animals on the common", mend_house: "mending the house", mill_works: "repairing the mill",
  mill: "working the mill", smithy: "at the forge", church: "serving at the church", oversee: "overseeing the demesne",
  housework: "keeping house", rest: "resting at home"};
const AWAY = {levy: "with the fyrd", town: "gone to town", greenwood: "outlawed in the greenwood", retinue: "in the lord's retinue",
  fled: "fled"};
const SRC = {"word of mouth": "word of mouth", traveller: "a traveller", messenger: "the lord's messenger",
  summons: "the summons", eyewitness: "being there"};

let D, T = 0, playing = false, speed = 1, sel = null, onlySel = false, everyday = false, lastMonth = -1;
const rec = {}, everyone = {}, monthOf = {}, hues = {};

fetch("data.json").then(async r => {
  const total = +r.headers.get("content-length") || 0, rd = r.body.getReader(), parts = [];
  let got = 0;
  for (;;) {
    const {done, value} = await rd.read();
    if (done) break;
    parts.push(value); got += value.length;
    $("run").textContent = `Loading the simulation export… ${(got / 1048576).toFixed(1)} MB` + (total ? ` of ${(total / 1048576).toFixed(1)}` : "");
  }
  const blob = new Blob(parts);
  D = JSON.parse(await blob.text());
  boot();
}).catch(e => { $("run").textContent = "Could not load data.json: " + e; });

function boot() {
  D.records.forEach(r => rec[r.id] = r);
  D.months.forEach(m => { monthOf[m.unit] = m; Object.values(m.people).forEach(p => everyone[p.id] = p); });
  const hids = [...new Set(D.months.flatMap(m => Object.keys(m.houses)))].sort();
  hids.forEach((h, i) => hues[h] = (i * 137.5 + 20) % 360);
  const M = D.meta;
  $("run").textContent = `${M.settlement_name}${M.domesday ? " (Domesday place, households as recorded in 1086)" : ""} · seed ${M.seed} · ${M.scenario === "record" ? "the recorded history" : "scenario " + M.scenario} · ${M.start} to ${M.end}`;
  $("scrub").max = D.weeks.length - 1;
  layout();
  drawStatic();
  // open on the resident with the most recorded events in the window (not the lord)
  const lordH = Object.values(D.months[1].houses).find(h => h.class === "lord");
  const score = id => D.records.filter(r => r.unit >= D.months[1].unit && r.category !== "everyday" && involves(r, id)).length;
  const last = D.months[D.months.length - 1].people;
  const misled = id => (last[id]?.beliefs || []).some(i => D.beliefs[i].accepted && !D.beliefs[i].true) ? 3 : 0;
  const first = Object.values(D.months[1].people).filter(p => p.alive && p.age >= 16 && (!lordH || p.household !== lordH.id))
    .sort((a, b) => score(b.id) + misled(b.id) - score(a.id) - misled(a.id))[0];
  select(first ? first.id : null);
  setT(0.3);
  requestAnimationFrame(tick);
}

// ---- time

const week = () => D.weeks[Math.min(D.weeks.length - 1, Math.floor(T))];
const snap = () => monthOf[week().unit];
const nameOf = id => everyone[id] ? everyone[id].name : (id || "someone");

function setT(t) {
  T = Math.max(0, Math.min(D.weeks.length - 1 + 0.999, t));
  const w = week();
  $("scrub").value = Math.floor(T);
  $("when").textContent = `${w.when} · week ${w.week} of 4`;
  if (w.unit !== lastMonth) { lastMonth = w.unit; monthChanged(); }
}

function monthChanged() {
  stats(); drawSeason(); drawGraves(); renderChron(); renderPerson();
}

let prev = 0;
function tick(now) {
  const dt = Math.min(0.1, (now - prev) / 1000); prev = now;
  if (playing) {
    const t = T + dt * speed / 3;
    if (t >= D.weeks.length) { playing = false; $("play").textContent = "Play"; }
    else { const before = Math.floor(T); setT(t); if (Math.floor(T) !== before) weekChanged(); }
  }
  drawPeople();
  requestAnimationFrame(tick);
}
function weekChanged() { if (sel) renderNow(); }

$("play").onclick = () => { playing = !playing; $("play").textContent = playing ? "Pause" : "Play"; if (playing && T >= D.weeks.length - 1) setT(0); };
$("back").onclick = () => { playing = false; $("play").textContent = "Play"; setT(Math.floor(T) - 1 + 0.3); weekChanged(); };
$("fwd").onclick = () => { playing = false; $("play").textContent = "Play"; setT(Math.floor(T) + 1 + 0.3); weekChanged(); };
$("scrub").oninput = e => { setT(+e.target.value + 0.3); weekChanged(); };
$("speed").onchange = e => speed = +e.target.value;
$("f-sel").onclick = e => { onlySel = !onlySel; e.target.setAttribute("aria-pressed", onlySel); renderChron(); };
$("f-every").onclick = e => { everyday = !everyday; e.target.setAttribute("aria-pressed", everyday); renderChron(); };
$("dlgx").onclick = () => $("dlg").close();
document.addEventListener("keydown", e => {
  if (e.target.tagName === "INPUT" || $("dlg").open) return;
  if (e.key === " ") { e.preventDefault(); $("play").click(); }
  if (e.key === "ArrowRight") $("fwd").click();
  if (e.key === "ArrowLeft") $("back").click();
});

// ---- header figures (all counted from the month's snapshot)

function stats() {
  const m = snap(), ps = Object.values(m.people);
  const here = ps.filter(p => p.alive && !p.away).length;
  const away = ps.filter(p => p.alive && p.away && p.away !== "retinue").length;
  const houses = Object.values(m.houses).filter(h => h.members.length).length;
  const died = ps.filter(p => !p.alive && p.died).length;
  const alive = new Set(ps.filter(p => p.alive).map(p => p.id));
  const feuds = m.rels.filter(r => r.rivalry >= 0.5 && alive.has(r.a) && alive.has(r.b)).length;
  const debts = m.debts.length;
  const wrong = ps.filter(p => p.alive && p.beliefs.some(i => D.beliefs[i].accepted && !D.beliefs[i].true)).length;
  const fig = [[here, "in the village"], [houses, "households"], [away, "away"], [died, "died since July 1066"],
    [wrong, "believe a false rumour"], [feuds, "bitter rivalries (≥ 0.5)"], [debts, "unpaid debts"]];
  $("stats").innerHTML = fig.map(([n, l]) => `<div class="stat"><b>${n}</b><span>${l}</span></div>`).join("");
}

// ---- the map

const G = {};             // svg groups
const A = {};             // place anchors: key -> {x, y, w, h}
function el(tag, attrs, parent) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function label(g, x, y, text, size = 15, fill = "#1d2118", anchor = "middle", weight = 700) {
  const t = el("text", {x, y, "font-size": size, fill, "text-anchor": anchor, "font-weight": weight, class: "svgt"}, g);
  t.textContent = text;
  return t;
}

function layout() {
  const m = D.months[1];
  const hs = [...new Set(D.months.flatMap(mm => Object.keys(mm.houses)))].sort().map(h => {
    for (const mm of D.months) if (mm.houses[h]) return mm.houses[h];
  });
  const lord = hs.find(h => h.class === "lord"), priest = hs.find(h => h.class === "priest");
  A.hall = {x: 470, y: 228, w: 90, h: 50};
  A.demesne = {x: 450, y: 60, w: 420, h: 140};
  A.church = {x: 700, y: 236, w: 70, h: 46};
  A.churchyard = {x: 790, y: 226, w: 96, h: 66};
  A.common = {x: 935, y: 170, w: 190, h: 170};
  A.smithy = {x: 930, y: 430, w: 56, h: 40};
  A.mill = {x: 175, y: 360, w: 60, h: 44};
  A.mill_works = A.mill;
  A.away = {x: 1015, y: 520, w: 175, h: 225};
  if (lord) A["house:" + lord.id] = A.hall;
  if (priest) A["house:" + priest.id] = {x: 615, y: 250, w: 44, h: 32};
  const rest = hs.filter(h => h !== lord && h !== priest);
  const n = rest.length, top = Math.ceil(n / 2);
  rest.forEach((h, i) => {
    const row = i < top ? 0 : 1, k = row ? i - top : i, cnt = row ? n - top : top;
    const x = 300 + k * (580 / Math.max(1, cnt - 1));
    A["house:" + h.id] = {x: Math.round(x), y: row ? 432 : 378 - 40, w: 38, h: 28, h0: h};
  });
  // the open fields: one strip per household with land, width by acres
  const land = hs.filter(h => h.land > 0 && h.class !== "lord");
  const tot = land.reduce((s, h) => s + h.land, 0);
  let x = 270;
  land.forEach(h => {
    const w = Math.max(14, 700 * h.land / tot);
    A["holding:" + h.id] = {x, y: 520, w: w - 3, h: 215, strip: true, h0: h};
    x += w;
  });
  A.houses = hs;
}

function drawStatic() {
  const svg = $("map");
  svg.innerHTML = "";
  const defs = el("defs", {}, svg);
  defs.innerHTML = `<linearGradient id="river" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#5d8fae"/><stop offset="1" stop-color="#3f6f8f"/></linearGradient>
  <pattern id="trees" width="26" height="24" patternUnits="userSpaceOnUse"><circle cx="8" cy="10" r="8" fill="#2f4a26"/><circle cx="20" cy="17" r="7" fill="#37552b"/><circle cx="7" cy="9" r="3" fill="#4b6a37"/></pattern>`;
  G.ground = el("g", {}, svg);
  el("rect", {x: 0, y: 0, width: W, height: H, fill: "#7d8f55"}, G.ground);
  // woodland (scenery)
  el("path", {d: "M0 0H430V40C380 90 300 70 250 130 200 190 120 160 60 230 30 260 0 250 0 250Z", fill: "url(#trees)"}, G.ground);
  el("path", {d: "M880 0H1200V150C1150 140 1120 120 1080 150 1040 170 1000 150 960 160 930 120 900 60 880 0Z", fill: "url(#trees)"}, G.ground);
  label(G.ground, 120, 60, "woodland", 15, "#e7e2cc", "middle", 500);
  label(G.ground, 1080, 60, "woodland", 15, "#e7e2cc", "middle", 500);
  // river (scenery)
  el("path", {d: "M130 0C160 120 250 220 205 330 160 440 120 540 200 640 240 690 250 730 255 760", stroke: "url(#river)", "stroke-width": 30, fill: "none", "stroke-linecap": "round"}, G.ground);
  label(G.ground, 92, 470, "Great Stour", 14, "#e7e2cc", "middle", 500).setAttribute("transform", "rotate(-72 92 470)");
  G.fields = el("g", {}, svg);
  // roads (scenery)
  el("path", {d: "M0 405H1200", stroke: "#b9a77d", "stroke-width": 16, fill: "none"}, G.ground);
  el("path", {d: "M735 405V290M515 405V290", stroke: "#b9a77d", "stroke-width": 9, fill: "none"}, G.ground);
  el("path", {d: "M205 380H275", stroke: "#b9a77d", "stroke-width": 9, fill: "none"}, G.ground);
  // neighbours (Domesday 1086, scenery) at their real bearing, on the map's edge
  G.places = el("g", {}, svg);
  G.near = el("g", {}, svg);
  const near = (D.neighbours || []).filter(n => !n.name.includes("Ashford")).slice(0, 7);
  near.forEach(nb => {
    const a = nb.bearing * Math.PI / 180, dx = Math.sin(a), dy = -Math.cos(a);
    const s = Math.min((W / 2 - 70) / Math.abs(dx || 1e-9), (H / 2 - 22) / Math.abs(dy || 1e-9));
    const x = W / 2 + dx * s, y = H / 2 + dy * s;
    const g = el("g", {}, G.near);
    el("rect", {x: x - 66, y: y - 14, width: 132, height: 28, rx: 14, fill: "#1f251ecc"}, g);
    label(g, x, y + 5, `${nb.name.replace(/[\[\]]/g, "")} · ${nb.km} km`, 13, "#ece6d6", "middle", 500);
  });
  // places
  const P = G.places;
  const box = (a, fill, rx = 3) => el("rect", {x: a.x, y: a.y, width: a.w, height: a.h, rx, fill}, P);
  box(A.demesne, "#9aa25e", 6);
  label(P, A.demesne.x + A.demesne.w / 2, A.demesne.y + 22, "the lord's demesne", 15, "#2a2d1a");
  box(A.common, "#8fae5f", 40);
  label(P, A.common.x + A.common.w / 2, A.common.y + 24, "common pasture", 15, "#26331b");
  // the lord's hall
  roofHouse(P, A.hall, "#8a5a3c", "#c9b48d");
  label(P, A.hall.x + A.hall.w / 2, A.hall.y + A.hall.h + 18, "hall", 14);
  // church and churchyard
  el("rect", {x: A.churchyard.x, y: A.churchyard.y, width: A.churchyard.w, height: A.churchyard.h, rx: 4, fill: "#6f8350", stroke: "#4e5b39"}, P);
  label(P, A.churchyard.x + A.churchyard.w / 2, A.churchyard.y + A.churchyard.h + 16, "churchyard", 13);
  roofHouse(P, A.church, "#6b6e72", "#d8d2c0");
  el("rect", {x: A.church.x + 4, y: A.church.y - 22, width: 18, height: 30, fill: "#d8d2c0", stroke: "#6b6e72"}, P);
  label(P, A.church.x + A.church.w / 2, A.church.y + A.church.h + 16, "church", 14);
  roofHouse(P, A.smithy, "#3e3b38", "#a59680");
  label(P, A.smithy.x + A.smithy.w / 2, A.smithy.y + A.smithy.h + 16, "smithy", 14);
  const usesMill = D.weeks.some(w => Object.values(w.where).some(ps => ps.some(p => p.startsWith("mill"))));
  roofHouse(P, A.mill, "#6a5640", "#b9a688");
  label(P, A.mill.x + A.mill.w / 2, A.mill.y + A.mill.h + 16, usesMill ? "mill" : "mill (no miller this run)", 13);
  A.houses.forEach(h => {
    const a = A["house:" + h.id];
    if (!a || a === A.hall) return;
    const col = `hsl(${hues[h.id]} 35% 38%)`;
    roofHouse(P, a, col, "#cdbb94");
  });
  // the away box
  el("rect", {x: A.away.x, y: A.away.y, width: A.away.w, height: A.away.h, rx: 10, fill: "#1f251ee6"}, P);
  label(P, A.away.x + 12, A.away.y + 22, "Away from Ashford", 15, "#ece6d6", "start");
  G.awayLabels = el("g", {}, P);
  svg.appendChild(G.near);
  G.graves = el("g", {}, svg);
  G.links = el("g", {}, svg);
  G.people = el("g", {}, svg);
  G.figs = {};
}

function roofHouse(g, a, roof, wall) {
  el("rect", {x: a.x + 3, y: a.y + a.h - 4, width: a.w, height: 6, fill: "#0003"}, g);
  el("rect", {x: a.x, y: a.y + a.h * 0.35, width: a.w, height: a.h * 0.65, fill: wall}, g);
  el("path", {d: `M${a.x - 3} ${a.y + a.h * 0.4}L${a.x + a.w / 2} ${a.y}L${a.x + a.w + 3} ${a.y + a.h * 0.4}Z`, fill: roof}, g);
}

function drawSeason() {
  // strips are tinted by the month (stubble after harvest, ploughland in autumn, bare in winter): calendar colour only
  const mo = week().when.slice(0, 3);
  const tint = {Aug: "#c9a64a", Sep: "#b59a5a", Oct: "#8a6d45", Nov: "#7a6342", Dec: "#8b8471", Jan: "#8d8775", Feb: "#7f7b5e"}[mo] || "#9a8a55";
  G.fields.innerHTML = "";
  for (const k in A) {
    const a = A[k];
    if (!a || !a.strip) continue;
    el("rect", {x: a.x, y: a.y, width: a.w, height: a.h, fill: tint, stroke: "#5b4a2e", "stroke-width": 1}, G.fields);
    for (let y = a.y + 8; y < a.y + a.h; y += 9) el("path", {d: `M${a.x + 2} ${y}H${a.x + a.w - 2}`, stroke: "#0001", "stroke-width": 2}, G.fields);
    const head = a.h0 && (everyone[a.h0.head] || null);
    if (a.w > 34) {
      const t = label(G.fields, a.x + a.w / 2, a.y + a.h - 8, `${head ? head.name.split(/[ ,]/)[0] : "—"} ${Math.round(a.h0.land)}a`, 12, "#2a2216", "middle", 500);
      if (a.w < 60) t.setAttribute("transform", `rotate(-90 ${a.x + a.w / 2} ${a.y + a.h - 8})`), t.setAttribute("text-anchor", "start");
    }
  }
  label(G.fields, 620, 512, "the open fields (one strip per household, width by acres held)", 13, "#1d2118", "middle", 500);
}

function drawGraves() {
  G.graves.innerHTML = "";
  const m = snap();
  const dead = Object.values(m.people).filter(p => !p.alive && p.died).sort((a, b) => a.id < b.id ? -1 : 1);
  dead.forEach((p, i) => {
    const x = A.churchyard.x + 10 + (i % 7) * 12, y = A.churchyard.y + 12 + Math.floor(i / 7) * 18;
    const g = el("g", {class: "person", tabindex: 0, "aria-label": `${p.name}, died ${p.died}`}, G.graves);
    el("path", {d: `M${x - 4} ${y + 9}V${y}A4 4 0 0 1 ${x + 4} ${y}V${y + 9}Z`, fill: "#cfcabb", stroke: "#4e5b39"}, g);
    const t = el("title", {}, g); t.textContent = `${p.name}, died ${p.died} (${p.death_cause || "cause not given"})`;
    g.onclick = () => select(p.id);
  });
}

// where a person is at week index i (and, for an errand, where they go later that week)
function placesAt(i, pid) {
  const w = D.weeks[i], m = monthOf[w.unit], p = m.people[pid];
  if (!p || !p.alive) return null;
  if (p.away && p.away !== "retinue") return ["away:" + p.away];
  const ps = w.where[pid];
  if (ps && ps.length) return ps;
  return ["house:" + p.household];
}

const slotCache = {};
function slot(place, pid, i) {
  // a figure's spot inside a place: a stable arrangement of everyone there that week (display only)
  const key = place + "|" + i;
  let order = slotCache[key];
  if (!order) {
    const w = D.weeks[i], m = monthOf[w.unit];
    order = Object.keys(m.people).filter(q => { const ps = placesAt(i, q); return ps && ps.includes(place); }).sort();
    slotCache[key] = order;
  }
  const k = Math.max(0, order.indexOf(pid));
  if (place.startsWith("away:")) {
    const kinds = ["levy", "town", "greenwood", "fled", "retinue"], row = kinds.indexOf(place.slice(5));
    return {x: A.away.x + 22 + (k % 9) * 17, y: A.away.y + 60 + Math.max(0, row) * 44};
  }
  let a = A[place.split(":")[0] === "house" || place.split(":")[0] === "holding" ? place : place.split(":")[0]];
  if (!a) a = A["house:" + (monthOf[D.weeks[i].unit].people[pid] || {}).household] || A.church;
  if (a.strip) return {x: a.x + a.w / 2 + ((k % 2) ? 6 : -6) * (a.w > 20 ? 1 : 0.4), y: a.y + 24 + k * 22};
  const big = a === A.demesne || a === A.common;
  const cols = big ? Math.min(Math.floor((a.w - 30) / 22), Math.max(2, order.length)) : Math.max(2, Math.round(Math.sqrt(order.length * 1.6)));
  const cx = a.x + a.w / 2, cy = a === A.demesne ? a.y + 48 : a === A.common ? a.y + 60 : a.y + a.h + 14;
  return {x: cx + ((k % cols) - (cols - 1) / 2) * (big ? 22 : 15), y: cy + Math.floor(k / cols) * (big ? 24 : 17)};
}

function posAt(t, pid) {
  const i = Math.floor(t), f = t - i;
  const now = placesAt(i, pid);
  if (!now) return null;
  const a = slot(now[0], pid, i);
  const was = i > 0 ? placesAt(i - 1, pid) : null;
  let p = a;
  if (was) {
    const b = slot(was[was.length - 1], pid, i - 1), e = Math.min(1, f / 0.3), s = e * e * (3 - 2 * e);
    p = {x: b.x + (a.x - b.x) * s, y: b.y + (a.y - b.y) * s};
  }
  if (now.length > 1 && f > 0.55) {          // an errand (to the mill or the smith) later in the week
    const c = slot(now[1], pid, i), e = Math.min(1, (f - 0.55) / 0.25), s = e * e * (3 - 2 * e);
    p = {x: a.x + (c.x - a.x) * s, y: a.y + (c.y - a.y) * s};
  }
  return p;
}

function figure(p) {
  const g = el("g", {class: "person", tabindex: 0, role: "button"}, G.people);
  const kid = p.age < 12, r = kid ? 4 : 5.5;
  const col = `hsl(${hues[p.household] || 0} 55% ${p.sex === "f" ? 62 : 44}%)`;
  el("ellipse", {cx: 1.5, cy: r + 6, rx: r + 1, ry: 2.2, fill: "#0004"}, g);
  el("path", {d: `M${-r} ${r + 5}Q0 ${-r} ${r} ${r + 5}Z`, fill: col, stroke: "#1b1d16", "stroke-width": 1}, g);
  el("circle", {cx: 0, cy: -2, r: kid ? 2.6 : 3.4, fill: "#e8cfa9", stroke: "#1b1d16", "stroke-width": 1}, g);
  const ring = el("circle", {cx: 0, cy: 2, r: 11, fill: "none", stroke: "#e0a83e", "stroke-width": 2.5, visibility: "hidden"}, g);
  const wound = el("path", {d: "M4 -9h5M6.5 -11.5v5", stroke: "#d0573f", "stroke-width": 2, visibility: "hidden"}, g);
  const tt = el("title", {}, g);
  g.onclick = () => select(p.id);
  g.onkeydown = e => { if (e.key === "Enter") select(p.id); };
  return {g, ring, wound, tt};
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
    f.ring.setAttribute("visibility", pid === sel ? "visible" : "hidden");
    f.wound.setAttribute("visibility", p.conditions.some(c => c.kind === "wounded" || c.kind === "maimed") ? "visible" : "hidden");
    f.tt.textContent = `${p.name}, ${p.age}: ${doing(p, i)}`;
  }
  for (const pid in G.figs) if (!seen.has(pid)) G.figs[pid].g.style.display = "none";
  if (sel && G.figs[sel] && seen.has(sel)) G.people.appendChild(G.figs[sel].g);
  drawLinks();
  // the away box's rows
  const rows = {};
  Object.values(m.people).forEach(p => { if (p.alive && p.away && p.away !== "retinue") rows[p.away] = (rows[p.away] || 0) + 1; });
  const sig = JSON.stringify(rows);
  if (G.awayLabels.dataset.sig !== sig) {
    G.awayLabels.dataset.sig = sig; G.awayLabels.innerHTML = "";
    ["levy", "town", "greenwood", "fled", "retinue"].forEach((k, r) => {
      if (rows[k]) label(G.awayLabels, A.away.x + 12, A.away.y + 46 + r * 44, `${AWAY[k] || k} (${rows[k]})`, 13, "#cfc9b6", "start", 500);
    });
    if (!Object.keys(rows).length) label(G.awayLabels, A.away.x + 12, A.away.y + 50, "nobody this month", 13, "#a9a693", "start", 500);
  }
}

function drawLinks() {
  G.links.innerHTML = "";
  if (!sel) return;
  const m = snap(), me = posAt(T, sel);
  if (!me) return;
  rels(sel, m).slice(0, 8).forEach(r => {
    const o = posAt(T, r.other);
    if (!o) return;
    const bad = r.rivalry >= 0.3 || r.affection < -0.1;
    el("path", {d: `M${me.x} ${me.y}L${o.x} ${o.y}`, stroke: bad ? "#d0573f" : "#f3e3b0", "stroke-width": 1.2 + 2 * Math.max(Math.abs(r.affection), r.rivalry), "stroke-opacity": 0.75, "stroke-dasharray": bad ? "5 4" : ""}, G.links);
  });
}

// ---- a person

function doing(p, i) {
  if (!p.alive) return `died ${p.died}`;
  if (p.away && p.away !== "retinue") return AWAY[p.away] || p.away;
  const w = D.weeks[i], a = w.activity[p.id], un = w.unable[p.id], ps = w.where[p.id] || [];
  let s = a ? ACT[a] || a : un ? (un[0] === "wounded" ? "laid up with a wound" : "too ill to work") : p.age < 10 ? "a child at home" : "at home";
  const errand = ps.find(x => x === "smithy" || x === "mill");
  if (errand && a !== errand) s += errand === "smithy" ? ", then to the smith with the household's tools" : ", then to the mill with the household's grain";
  return s;
}

function rels(pid, m) {
  return m.rels.filter(r => r.a === pid || r.b === pid).map(r => ({...r, other: r.a === pid ? r.b : r.a}))
    .sort((x, y) => (Math.abs(y.affection) + y.rivalry + Math.abs(y.trust - 0.5)) - (Math.abs(x.affection) + x.rivalry + Math.abs(x.trust - 0.5)));
}

function select(pid) {
  sel = pid; tab = tab || "now";
  renderPerson(); renderChron();
}

let tab = "now";
function renderPerson() {
  if (!sel) return;
  const m = snap(), p = m.people[sel] || everyone[sel];
  const h = m.houses[p.household];
  const occ = p.occupation === "child" ? "child" : p.occupation;
  $("pcard").innerHTML = `<p class="pname">${esc(p.name)}${p.alive ? ", " + p.age : ""}</p>
    <div class="psub">${esc(occ)} · ${esc(h ? h.name : p.household)}${p.incomer ? " · came from elsewhere" : ""} · <span class="tag">generated person</span></div>
    <div class="doing" id="doing"></div>
    <div class="tabs" role="tablist">${[["now", "State"], ["mind", "Beliefs and memories"], ["ties", "Relationships"], ["acts", "Decisions"]]
      .map(([k, l]) => `<button role="tab" data-tab="${k}" aria-pressed="${tab === k}">${l}</button>`).join("")}</div>`;
  $("pcard").querySelectorAll("[data-tab]").forEach(b => b.onclick = () => { tab = b.dataset.tab; renderPerson(); });
  renderNow();
  $("pane").innerHTML = ({now: paneNow, mind: paneMind, ties: paneTies, acts: paneActs})[tab](p, m);
  wireRecs($("pane"));
  $("pane").querySelectorAll("[data-who]").forEach(b => b.onclick = () => select(b.dataset.who));
}

function renderNow() {
  if (!sel || !$("doing")) return;
  const m = snap(), p = m.people[sel] || everyone[sel], i = Math.floor(T);
  const w = D.weeks[i];
  $("doing").innerHTML = `<b>This week (${esc(w.when)}, week ${w.week}):</b> ${esc(doing(p, i))}.${p.goal && p.alive ? ` <span class="src">Goal: ${esc(p.goal)}</span>` : ""}`;
}

const bar = (l, v, lo = 0, hi = 1, neg = false) => {
  const mid = lo < 0, pct = mid ? Math.abs(v) / hi * 50 : (v - lo) / (hi - lo) * 100;
  return `<div class="row"><span>${esc(l)}</span><div class="bar ${mid ? "mid" : ""} ${neg || (mid && v < 0) ? "neg" : ""}"><i style="width:${Math.min(100, pct).toFixed(0)}%;${mid && v < 0 ? `left:${(50 - pct).toFixed(0)}%` : ""}"></i></div><span>${(+v).toFixed(2)}</span></div>`;
};
const who = id => id && everyone[id] ? `<button class="rec" data-who="${esc(id)}">${esc(everyone[id].name)}</button>` : esc(id || "");
const rlink = id => id && rec[id] ? `<button class="rec" data-rec="${esc(id)}">record ${esc(id)}</button>` : (id ? `<span class="src">${esc(rootText(id))}</span>` : "");

function paneNow(p, m) {
  const h = m.houses[p.household];
  const cond = p.conditions.map(c => `<span class="tag bad">${esc(c.kind)} since ${esc(c.since)}</span> ${rlink(c.record)}`).join("<br>");
  const flags = Object.entries(p.flags).filter(([k, v]) => v && !k.includes(":") && !/^(summoned|summons)$/.test(k)).map(([k, v]) => `<span class="tag">${esc(k.replace(/_/g, " "))}${typeof v === "string" ? ": " + esc(D.news[v]?.short || v.replace(/^battle:/, "")) : ""}</span>`).join("");
  const debts = m.debts.filter(d => h && (d.debtor === h.id || d.creditor === h.id)).map(d =>
    `<div class="item">${d.debtor === h.id ? "Owes " + esc(m.houses[d.creditor]?.name || d.creditor) : esc(m.houses[d.debtor]?.name || d.debtor) + " owes them"}: ${d.amount_pm} person-months of food (${esc(d.kind)}${d.due ? ", due " + esc(d.due) : ""}) ${rlink(d.record)}</div>`).join("");
  return `<p class="src">As the engine holds it at the end of ${esc(m.when)}.</p>
  ${!p.alive ? `<p><span class="tag bad">Died ${esc(p.died)}</span> ${esc(p.death_cause)}</p>` : ""}
  ${p.away ? `<p><span class="tag">${esc(AWAY[p.away] || p.away)}</span></p>` : ""}
  ${bar("health", p.health)}${bar("standing", p.standing)}${bar("stress", p.stress, 0, 1, true)}${bar("tiredness", p.fatigue, 0, 1, true)}
  ${cond ? `<h3>Conditions</h3>${cond}` : ""}${flags ? `<h3>Marks of their life</h3>${flags}` : ""}
  <h3>Personality</h3>${Object.entries(p.persona).map(([k, v]) => bar(k, v)).join("")}
  <h3>Skills</h3>${Object.entries(p.skills).map(([k, v]) => bar(k, v)).join("")}
  ${h ? `<h3>Household</h3><div class="item">${esc(h.name)} · ${esc(h.class)} · ${h.land} acres · ${h.animals} animals · food for ${h.food_pm} person-months · ${h.members.length} living there</div>${debts}` : ""}`;
}

function rootText(id) {
  if (id.startsWith("roll:")) return "chance (" + id.slice(5) + ")";
  if (id === "start") return "the founding state";
  if (id.startsWith("fact:")) return "the shared economy (" + id.split(":")[1] + ")";
  return "History Engine event " + id;
}

function paneMind(p, m) {
  const unit = m.unit;
  const bs = p.beliefs.map(i => D.beliefs[i]);
  const heard = new Set(bs.map(b => b.news));
  const happened = Object.values(D.news).filter(n => n.record && rec[n.record] && rec[n.record].unit <= unit);
  const unheard = happened.filter(n => !heard.has(n.id));
  const card = b => {
    const n = D.news[b.news];
    const verdict = !b.accepted ? `<span class="tag">heard, did not believe</span>` : b.true ? `<span class="tag good">matches what happened</span>` : `<span class="tag bad">believes a wrong version</span>`;
    return `<div class="item">${verdict}<div><b>${b.accepted ? "Believes" : "Was told"}:</b> ${esc(b.text)}</div>
      <div class="src">Confidence ${b.confidence} · from ${esc(SRC[b.source] || b.source)}${b.from ? " (" + who(b.from) + ")" : ""} · ${esc(b.when)}</div>
      ${!b.true && n ? `<div class="truth"><b>What happened:</b> ${esc(n.text)} <span class="src">(${esc(n.status)} history, ${esc(n.happened)})</span> ${rlink(n.record)}</div>` : ""}</div>`;
  };
  const mems = p.memories.map(([i, wt]) => [D.memories[i], wt]);
  return `<p class="src">What ${esc(p.name.split(/[ ,]/)[0])} knows is only what reached them: news travels by messenger, summons, travellers and word of mouth, and can change on the way.</p>
  <h3>News they have heard (${bs.length})</h3>${bs.length ? bs.sort((a, b) => a.when < b.when ? 1 : -1).map(card).join("") : `<p class="empty">Nothing yet.</p>`}
  ${unheard.length ? `<h3>Has happened, but they have not heard</h3>${unheard.map(n => `<div class="item">${esc(n.text)} <span class="src">(${esc(n.happened)})</span></div>`).join("")}` : ""}
  <h3>Memories (${mems.length}, strongest first; they fade)</h3>
  ${mems.length ? mems.map(([mm, wt]) => `<div class="item"><span class="tag ${/grievance|cheated|fear|grief|shame/.test(mm.kind) ? "bad" : /gratitude|love|pride|comrade/.test(mm.kind) ? "good" : ""}">${esc(mm.kind)}</span>${mm.true ? "" : `<span class="tag bad">not true</span>`}
    ${esc(mm.text)}${mm.about ? ` <span class="src">about ${who(mm.about)}</span>` : ""}<div class="src">${esc(mm.when)} · weight ${wt.toFixed(2)} · ${rlink(mm.record)}</div></div>`).join("") : `<p class="empty">None.</p>`}`;
}

function paneTies(p, m) {
  const fam = [];
  if (p.spouse) fam.push(["spouse", p.spouse]);
  p.parents.forEach(x => fam.push(["parent", x]));
  p.children.forEach(x => fam.push(["child", x]));
  const h = m.houses[p.household];
  if (h) h.members.filter(x => x !== p.id && !fam.some(f => f[1] === x)).forEach(x => fam.push(["same household", x]));
  const met = (D.met[m.unit] || {})[p.id] || [];
  const rs = rels(p.id, m);
  return `<h3>Family and household</h3>${fam.length ? fam.map(([k, x]) => `<div class="item"><span class="tag">${k}</span>${who(x)}${everyone[x] && !(m.people[x] || everyone[x]).alive ? ' <span class="tag bad">dead</span>' : ""}</div>`).join("") : `<p class="empty">None in the village.</p>`}
  <h3>How they stand with others (${rs.length})</h3><p class="src">Affection −1 to 1, trust 0 to 1 (0.5 to start), rivalry 0 to 1. The engine keeps one value per pair for now (who-thinks-what-of-whom is still being built).</p>
  ${rs.length ? rs.slice(0, 25).map(r => `<div class="item">${who(r.other)} <span class="src">last changed by: ${esc(r.last)}</span>
    ${bar("affection", r.affection, -1, 1)}${bar("trust", r.trust)}${r.rivalry ? bar("rivalry", r.rivalry, 0, 1, true) : ""}</div>`).join("") : `<p class="empty">No ties beyond the starting values.</p>`}
  <h3>Met at work this month (${met.length})</h3><p>${met.map(who).join(", ") || `<span class="empty">Nobody.</span>`}</p>`;
}

function involves(r, pid) { return r.actor === pid || r.target === pid || (r.involved || []).includes(pid); }

function paneActs(p, m) {
  const rs = D.records.filter(r => involves(r, p.id) && r.unit <= m.unit).reverse();
  return rs.length ? rs.map(r => `<div class="item"><span class="src">${esc(r.when)}</span> ${esc(r.text)}
    ${r.why && r.actor === p.id ? `<div class="src">Why: ${esc(r.why)}</div>` : ""}<div>${rlink(r.id)}</div></div>`).join("")
    : `<p class="empty">No recorded decisions or events in this window.</p>`;
}

// ---- the chronicle

function kindTag(r) {
  if (r.kind === "world") return `<span class="k world">realm · ${esc(r.status)}</span>`;
  if (/falls|dies|died|cut down/.test(r.text) && r.kind !== "decision") return `<span class="k death">${esc(r.category)}</span>`;
  return `<span class="k">${esc(r.category)}</span>`;
}

function renderChron() {
  if (!D) return;
  const u = snap().unit, start = D.months[1].unit;
  const rs = D.records.filter(r => r.unit >= start && r.unit <= u && (everyday || r.category !== "everyday") && (!onlySel || !sel || involves(r, sel)));
  const by = {};
  rs.forEach(r => (by[r.unit] = by[r.unit] || []).push(r));
  const units = Object.keys(by).map(Number).sort((a, b) => b - a);
  $("chron").innerHTML = units.length ? units.map(un => `<div class="mon">${esc(by[un][0].when)}${un === u ? " · this month" : ""}</div>` +
    by[un].map(r => `<button class="ev ${sel && involves(r, sel) ? "sel" : ""}" data-rec="${esc(r.id)}">${kindTag(r)}${esc(r.text)}</button>`).join("")).join("")
    : `<p class="empty">Nothing recorded yet${onlySel ? " for this person" : ""}.</p>`;
  wireRecs($("chron"));
}

function wireRecs(root) {
  root.querySelectorAll("[data-rec]").forEach(b => b.onclick = () => openRec(b.dataset.rec));
}

const LEDGER = e => {
  const w = e.person ? who(e.person) : e.a ? `${who(e.a)} and ${who(e.b)}` : esc(e.subject || e.household || "");
  const ch = e.old !== undefined && e.new !== undefined ? ` ${esc(e.old)} → ${esc(e.new)}` : e.weight !== undefined ? ` (weight ${e.weight})` : e.kg !== undefined ? ` ${e.kg} kg` : "";
  return `<div class="item"><span class="tag">${esc(e.kind)}</span>${w}: ${esc(String(e.what || e.kind).replace(/_/g, " "))}${e.about ? " about " + who(e.about) : ""}${ch}</div>`;
};

function openRec(id) {
  const r = rec[id];
  if (!r) return;
  const chain = [];
  const walk = (x, d) => {
    if (d > 6) return;
    (rec[x]?.cause || []).forEach(c => { chain.push([d, c]); if (rec[c]) walk(c, d + 1); });
  };
  walk(id, 0);
  const led = (D.ledger[id] || []);
  const opts = (r.considered || []);
  const mx = Math.max(1e-6, ...opts.map(o => Math.abs(o[1])));
  $("dlgin").innerHTML = `<p class="src">${esc(r.when)} · ${esc(r.kind)} · ${esc(r.category)} · ${r.kind === "world" ? esc(r.status) + " history" : "generated"} · record ${esc(r.id)}</p>
  <h2>${esc(r.text)}</h2>
  ${r.why ? `<p><b>Why:</b> ${esc(r.why)}</p>` : ""}
  ${opts.length ? `<h3>Options weighed</h3>${opts.map(([a, s]) => `<div class="row"><span>${esc(String(a).replace(/_/g, " "))}</span><div class="bar ${s < 0 ? "neg" : ""}"><i style="width:${(Math.abs(s) / mx * 100).toFixed(0)}%"></i></div><span>${(+s).toFixed(2)}</span></div>`).join("")}` : ""}
  ${r.not_taken ? `<p class="src">Closest option passed over: ${esc(r.not_taken)}</p>` : ""}
  ${(r.could_not || []).length ? `<p class="src">Could not: ${esc(JSON.stringify(r.could_not))}</p>` : ""}
  ${r.response ? `<p><b>The other's response:</b> ${esc(r.response)}${r.response_why ? ` <span class="src">${esc(r.response_why)}</span>` : ""}</p>` : ""}
  ${r.outcome ? `<p><b>Outcome:</b> ${esc(r.outcome)}</p>` : ""}
  ${(r.involved || []).length ? `<p class="src">People involved: ${r.involved.map(who).join(", ")}</p>` : ""}
  <h3>Because (the records this one cites, followed back)</h3>
  <div>${chain.length ? chain.map(([d, c]) => `<div class="chain" style="margin-left:${6 + d * 14}px">${rec[c] ? `<span class="src">${esc(rec[c].when)}</span> ${esc(rec[c].text)} ${rlink(c)}` : `<span class="src">root: ${esc(rootText(c))}</span>`}</div>`).join("") : `<p class="empty">No causes recorded.</p>`}</div>
  <h3>What it changed (consequence ledger)</h3>${led.length ? led.map(LEDGER).join("") : `<p class="empty">No ledger entries for this record.</p>`}`;
  wireRecs($("dlgin"));
  $("dlgin").querySelectorAll("[data-who]").forEach(b => b.onclick = () => { $("dlg").close(); select(b.dataset.who); });
  if (!$("dlg").open) $("dlg").showModal();
}
}
