import Link from "next/link";
import { SECTIONS, STATUS, Summary, fmtDate } from "@/lib/model";

export function StatusTag({ s, demo }: { s: Summary["status"]; demo: boolean }) {
  return (
    <span className="tags">
      {demo && <span className="tag tag-demo">Demonstration</span>}
      <span className={`tag tag-${s}`}>{STATUS[s].stamp}</span>
    </span>
  );
}

export function StoryCard({ a, i }: { a: Summary; i: number }) {
  return (
    <article className="story-card">
      <div className={`card-art card-art-${i % 3}`}>
        <span>{SECTIONS[a.section] ?? a.section}</span>
        <b>{a.problems}<small> {a.problems === 1 ? "problem" : "problems"}</small> · {a.credits}<small> {a.credits === 1 ? "fair cop" : "fair cops"}</small></b>
      </div>
      <div className="card-content">
        <div className="meta-line"><StatusTag s={a.status} demo={a.demo} /><span>{fmtDate(a.published_at)}</span></div>
        <h3><Link href={`/articles/${a.id}/`}>{a.bbw_headline ?? a.original_headline}</Link></h3>
        <p className="was">Originally: “{a.original_headline}”</p>
        <p>{a.lead}</p>
        <Link className="text-link" href={`/articles/${a.id}/`}>Read the analysis <span>↗</span></Link>
      </div>
    </article>
  );
}
