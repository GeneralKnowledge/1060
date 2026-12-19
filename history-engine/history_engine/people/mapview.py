"""Journeys on a map: one self-contained HTML page (Leaflet and OpenStreetMap
tiles load from the web when the page is opened).

Solid lines are recorded journeys, dashed lines generated ones; circles show
how uncertain a place is. A slider moves through time month by month and
shows where everyone is, and which timeline they are in."""

from __future__ import annotations

import json

from .timeline import unit_date
from .views import journey

COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#e377c2", "#17becf",
           "#7f7f7f", "#bcbd22", "#393b79", "#637939", "#843c39", "#7b4173", "#3182bd", "#e6550d"]


def payload(timelines, people):
    data = {"timelines": [], "start": None, "end": None}
    lo, hi = 10 ** 9, -10 ** 9
    for tl in timelines:
        tdata = {"name": tl.name, "people": []}
        for i, pid in enumerate(people):
            legs = journey(tl, pid)
            if not legs:
                continue
            out = []
            for x in legs:
                lo, hi = min(lo, x["from"]), max(hi, x["to"])
                if x["lon"] is None:
                    continue
                out.append({"from": x["from"], "to": x["to"], "lon": x["lon"], "lat": x["lat"], "km": x["km"] or 0,
                            "place": x["name"], "origin": x["origin"], "dates": f"{x['from_date']} – {x['to_date']}",
                            "unc": x["uncertainty_days"] or 0})
            tdata["people"].append({"id": pid, "name": tl.ds.short(pid), "colour": COLOURS[i % len(COLOURS)],
                                    "legs": out})
        data["timelines"].append(tdata)
    data["start"], data["end"] = lo, hi
    data["labels"] = {u: str(unit_date(u)) for u in range(lo, hi + 1)}
    return data


PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>People &amp; Journeys</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>body{margin:0;font:14px system-ui,sans-serif}#map{position:absolute;top:84px;bottom:0;left:0;right:0}
#bar{padding:8px 12px;height:68px;box-sizing:border-box}#bar label{margin-right:12px}
#when{font-weight:600;min-width:110px;display:inline-block}.key{display:inline-block;width:10px;height:10px;margin-right:4px}</style>
</head><body><div id="bar">
<label>Timeline <select id="tl"></select></label>
<input id="t" type="range" style="width:45%"> <span id="when"></span>
<div id="legend" style="margin-top:6px"></div></div><div id="map"></div>
<script>
const D = __DATA__;
const map = L.map('map').setView([34, 45], 4);
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png', {attribution: '&copy; OpenStreetMap'}).addTo(map);
const sel = document.getElementById('tl'), t = document.getElementById('t');
D.timelines.forEach((x, i) => sel.add(new Option(x.name, i)));
t.min = D.start; t.max = D.end; t.value = D.start;
let layer = L.layerGroup().addTo(map), now = L.layerGroup().addTo(map);
function draw() {
  layer.clearLayers();
  const T = D.timelines[sel.value];
  document.getElementById('legend').innerHTML = T.people.map(p =>
    `<span style="margin-right:10px"><span class="key" style="background:${p.colour}"></span>${p.name}</span>`).join('') +
    ' <i>solid = recorded, dashed = generated, circle = place uncertainty</i>';
  T.people.forEach(p => {
    for (let i = 1; i < p.legs.length; i++) {
      const a = p.legs[i-1], b = p.legs[i];
      L.polyline([[a.lat, a.lon], [b.lat, b.lon]], {color: p.colour, weight: 2,
        dashArray: b.origin === 'recorded' ? null : '6 6'}).addTo(layer);
    }
    p.legs.forEach(l => {
      if (l.km > 15) L.circle([l.lat, l.lon], {radius: l.km * 1000, color: p.colour, weight: 1, fillOpacity: 0.04}).addTo(layer);
      L.circleMarker([l.lat, l.lon], {radius: 3, color: p.colour}).bindPopup(
        `<b>${p.name}</b><br>${l.place}<br>${l.dates}<br>${l.origin}` +
        (l.unc ? `<br>dates uncertain by about ${l.unc} days` : '') + (l.km ? `<br>place uncertain by about ${l.km} km` : '')).addTo(layer);
    });
  });
  tick();
}
function tick() {
  now.clearLayers();
  const u = +t.value, T = D.timelines[sel.value];
  document.getElementById('when').textContent = D.labels[u];
  T.people.forEach(p => {
    const l = p.legs.find(l => l.from <= u && u <= l.to);
    if (l) L.marker([l.lat, l.lon], {title: p.name}).bindTooltip(p.name, {permanent: true, direction: 'right'}).addTo(now);
  });
}
sel.onchange = draw; t.oninput = tick; draw();
</script></body></html>"""


def write_html(timelines, people, path):
    import pathlib
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(PAGE.replace("__DATA__", json.dumps(payload(timelines, people))))
