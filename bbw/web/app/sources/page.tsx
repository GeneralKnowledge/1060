import type { Metadata } from "next";
import Link from "next/link";
import { Footer, Masthead } from "@/components/Chrome";
import { fmtDate, fmtTime, getAll, getOwnGoals, getRegistry } from "@/lib/articles";

export const metadata: Metadata = { title: "Sources and corrections" };

export default function SourcesPage() {
  const all = getAll();
  const goals = getOwnGoals();
  const reg = getRegistry();
  const role = { audited: "Audited", comparison: "Other reporting", evidence: "Evidence" } as Record<string, string>;
  return (
    <main>
      <Masthead compact date={fmtDate(new Date().toISOString())} />
      <section className="section-block" id="registry">
        <div className="section-heading"><div><p className="eyebrow">Who we read, and what we may do with it</p><h2>Source registry</h2></div></div>
        <div className="table-wrap"><table className="gap-table src-table">
          <thead><tr><th scope="col">Source</th><th scope="col">Role</th><th scope="col">Subjects</th><th scope="col">Full text?</th><th scope="col">What we keep</th><th scope="col">What we show</th><th scope="col">Conditions</th></tr></thead>
          <tbody>{reg.sources.map((s) => (
            <tr key={s.id}><th scope="row">{s.name}{s.role === "audited" && !s.enabled ? <small> (registered, not yet polled)</small> : null}</th>
              <td>{role[s.role]}</td>
              <td>{s.categories.length ? s.categories.map((c) => reg.categories.find((x) => x.id === c)?.nav ?? c).join(", ") : "all"}</td>
              <td>{s.permissions.fetch_full_text ? "yes" : "no"}</td><td>{String(s.permissions.store_original)}</td>
              <td>{String(s.permissions.public_text)}</td><td>{String(s.permissions.conditions)}</td></tr>))}</tbody>
        </table></div>
      </section>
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
