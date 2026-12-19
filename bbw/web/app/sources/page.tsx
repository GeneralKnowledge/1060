import type { Metadata } from "next";
import Link from "next/link";
import { Footer, Masthead } from "@/components/Chrome";
import { fmtDate, fmtTime, getAll, getOwnGoals } from "@/lib/articles";

export const metadata: Metadata = { title: "Sources and corrections" };

export default function SourcesPage() {
  const all = getAll();
  const goals = getOwnGoals();
  return (
    <main>
      <Masthead compact date={fmtDate(new Date().toISOString())} />
      <section className="section-block">
        <div className="section-heading"><div><p className="eyebrow">Everything we cited</p><h2>Sources & evidence</h2></div></div>
        <div className="source-list">
          {all.flatMap((a) => a.evidence.map((e) => (
            <div className="source-item" key={`${a.id}-${e.id}`}>
              <span className="source-number">{e.id}</span>
              <span><b>{e.title}</b>
                <small>{e.kind} · fetched {fmtTime(e.fetched_at)} · used in <Link href={`/articles/${a.id}/#evidence`}>{a.bbw.headline ?? a.original.headline}</Link>{a.demo ? " (demonstration)" : ""}</small>
              </span>
            </div>
          )))}
        </div>
      </section>
      <section className="section-block" id="own-goals">
        <div className="section-heading"><div><p className="eyebrow">Corrections</p><h2>Our own goals</h2></div></div>
        <p className="intro-copy">When the BBC changes a story or new evidence arrives, BBW re-runs its investigation and publishes a new
          revision. The old one stays online, and every change of mind is listed here. No silent edits.</p>
        {goals.length ? goals.slice().reverse().map((g, i) => (
          <div className="finding-card" key={i}>
            <p className="small-note">{fmtTime(g.t)} · <Link href={`/articles/${g.story}/`}>{g.story}</Link> revision {g.rev} · {g.reason}</p>
            {g.dropped.map((d) => <p key={d}>Withdrawn: <s>{d}</s></p>)}
            {g.added.map((d) => <p key={d}>New: {d}</p>)}
          </div>
        )) : <p className="small-note">No revisions yet.</p>}
      </section>
      <Footer />
    </main>
  );
}
