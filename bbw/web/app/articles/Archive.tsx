"use client";
import { useMemo, useState } from "react";
import { StoryCard } from "@/components/Cards";
import { SECTIONS, STATUS, Summary } from "@/lib/model";

export default function Archive({ items }: { items: Summary[] }) {
  const [q, setQ] = useState("");
  const [section, setSection] = useState("all");
  const [status, setStatus] = useState("all");
  const shown = useMemo(() => items.filter((a) =>
    (section === "all" || a.section === section) && (status === "all" || a.status === status) &&
    (!q || `${a.bbw_headline} ${a.original_headline} ${a.lead}`.toLowerCase().includes(q.toLowerCase()))), [items, q, section, status]);
  return (
    <>
      <div className="filters">
        <input id="archive-search" aria-label="Search articles" placeholder="Search headlines" value={q} onChange={(e) => setQ(e.target.value)} />
        <select id="archive-section" aria-label="Section" value={section} onChange={(e) => setSection(e.target.value)}>
          <option value="all">All sections</option>
          {Object.entries(SECTIONS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <select id="archive-status" aria-label="Status" value={status} onChange={(e) => setStatus(e.target.value)}>
          <option value="all">Any status</option>
          {Object.entries(STATUS).map(([k, v]) => <option key={k} value={k}>{v.stamp}</option>)}
        </select>
      </div>
      <div className="story-grid">
        {shown.map((a, i) => <StoryCard key={a.id} a={a} i={i} />)}
        {!shown.length && <p className="intro-copy">Nothing matches.</p>}
      </div>
    </>
  );
}
