import Link from "next/link";
import { AUDIT, AuditStatus, Area, Category, Item, STATUS, Summary, fmtDate } from "@/lib/model";

export function StatusTag({ s, demo }: { s: Summary["status"]; demo: boolean }) {
  return (
    <span className="tags">
      {demo && <span className="tag tag-demo">Fictional demonstration</span>}
      <span className={`tag tag-${s}`}>{STATUS[s].stamp}</span>
    </span>
  );
}

export function AuditTag({ s, demo }: { s: AuditStatus; demo: boolean }) {
  return (
    <span className="tags">
      {demo && <span className="tag tag-demo">Fictional demonstration</span>}
      <span className={`tag audit-${s}`} title={AUDIT[s].note}>{AUDIT[s].label}</span>
    </span>
  );
}

const catName = (id: string, cats: Category[]) => cats.find((c) => c.id === id)?.nav ?? id;
const areaName = (id: string, areas: Area[]) => areas.find((a) => a.id === id)?.name ?? id;

/** A compact row for any story, checked or not. */
export function ItemRow({ it, cats, areas }: { it: Item; cats: Category[]; areas: Area[] }) {
  return (
    <article className="item-row">
      <div className="meta-line">
        <AuditTag s={it.audit_status} demo={it.demo} />
        <span><Link href={`/${it.primary_category}/`}>{catName(it.primary_category, cats)}</Link>
          {it.categories.length > 0 && <> · also {it.categories.map((c, i) => <span key={c}>{i ? ", " : ""}<Link href={`/${c}/`}>{catName(c, cats)}</Link></span>)}</>}
        </span>
        <span>{it.areas.map((a, i) => <span key={a}>{i ? ", " : ""}<Link href={`/regions/${a}/`}>{areaName(a, areas)}</Link></span>)}</span>
        <span>{fmtDate(it.date)}</span>
      </div>
      <h3>{it.article ? <Link href={`/articles/${it.article}/`}>{it.headline}</Link> : it.headline}</h3>
      {it.article ? (
        <p className="was">Originally: “{it.original_headline}” · {it.problems} {it.problems === 1 ? "problem" : "problems"} · {it.credits} {it.credits === 1 ? "fair cop" : "fair cops"}</p>
      ) : (
        <p className="was">{it.source}{it.demo ? "" : <> · <a href={it.url} rel="noopener">read the original ↗</a></>}
          {it.provisional && " · subject and place from the feed, not yet checked"}</p>
      )}
    </article>
  );
}

export function StoryCard({ a, i, cats }: { a: Summary; i: number; cats: Category[] }) {
  return (
    <article className="story-card">
      <div className={`card-art card-art-${i % 3}`}>
        <span>{catName(a.classification.primary_category, cats)}</span>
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
