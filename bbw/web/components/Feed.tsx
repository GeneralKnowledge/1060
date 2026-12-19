"use client";
import { useMemo, useState } from "react";
import { ItemRow } from "@/components/Cards";
import { AUDIT, Area, Category, Item } from "@/lib/model";

const DAY = 86400000;
const nationOf = (id: string, areas: Area[]) => {
  let a = areas.find((x) => x.id === id);
  while (a && a.kind === "region") a = areas.find((x) => x.id === a!.parent);
  return a?.id ?? "uk";
};

/** Filterable story list: nation, region, source, date, status, subject, words. */
export default function Feed({ items, cats, areas, fixedCategory, fixedArea, idp = "feed" }:
  { items: Item[]; cats: Category[]; areas: Area[]; fixedCategory?: string; fixedArea?: string; idp?: string }) {
  const [q, setQ] = useState("");
  const [nation, setNation] = useState("all");
  const [region, setRegion] = useState("all");
  const [source, setSource] = useState("all");
  const [when, setWhen] = useState("any");
  const [status, setStatus] = useState("all");
  const [cat, setCat] = useState("all");
  const sources = [...new Set(items.map((i) => i.source))].sort();
  const nations = areas.filter((a) => a.kind === "uk" || a.kind === "nation");
  const regions = areas.filter((a) => a.kind === "region" && (nation === "all" || a.parent === nation));
  const newest = Date.now();
  const shown = useMemo(() => items.filter((it) =>
    (nation === "all" || it.areas.some((a) => a === nation || nationOf(a, areas) === nation)) &&
    (region === "all" || it.areas.includes(region)) &&
    (source === "all" || it.source === source) &&
    (status === "all" || it.audit_status === status) &&
    (cat === "all" || it.primary_category === cat || it.categories.includes(cat)) &&
    (when === "any" || newest - Date.parse(it.date) <= Number(when) * DAY) &&
    (!q || `${it.headline} ${it.original_headline} ${it.places.join(" ")} ${it.lead}`.toLowerCase().includes(q.toLowerCase()))),
  [items, q, nation, region, source, when, status, cat, areas, newest]);
  return (
    <>
      <div className="filters" role="search">
        <input id={`${idp}-search`} aria-label="Search headlines and places" placeholder="Search headlines and places" value={q} onChange={(e) => setQ(e.target.value)} />
        {!fixedArea && <select id={`${idp}-nation`} aria-label="Nation" value={nation} onChange={(e) => { setNation(e.target.value); setRegion("all"); }}>
          <option value="all">All of the UK</option>
          {nations.map((n) => <option key={n.id} value={n.id}>{n.name}</option>)}
        </select>}
        <select id={`${idp}-region`} aria-label="Region" value={region} onChange={(e) => setRegion(e.target.value)}>
          <option value="all">Any region</option>
          {regions.map((r) => <option key={r.id} value={r.id}>{r.name}</option>)}
        </select>
        {!fixedCategory && <select id={`${idp}-subject`} aria-label="Subject" value={cat} onChange={(e) => setCat(e.target.value)}>
          <option value="all">Any subject</option>
          {cats.map((c) => <option key={c.id} value={c.id}>{c.name}</option>)}
        </select>}
        <select id={`${idp}-source`} aria-label="Source" value={source} onChange={(e) => setSource(e.target.value)}>
          <option value="all">Any source</option>
          {sources.map((s) => <option key={s} value={s}>{s}</option>)}
        </select>
        <select id={`${idp}-date`} aria-label="Date" value={when} onChange={(e) => setWhen(e.target.value)}>
          <option value="any">Any date</option><option value="1">Last day</option><option value="7">Last week</option><option value="30">Last month</option>
        </select>
        <select id={`${idp}-status`} aria-label="Audit status" value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="all">Any audit status</option>
          {Object.entries(AUDIT).map(([k, v]) => <option key={k} value={k}>{v.label}</option>)}
        </select>
      </div>
      <p className="small-note" aria-live="polite">{shown.length} of {items.length} stories</p>
      <div className="item-list">
        {shown.map((it) => <ItemRow key={it.id} it={it} cats={cats} areas={areas} />)}
        {!shown.length && <p className="intro-copy">Nothing matches.</p>}
      </div>
    </>
  );
}
