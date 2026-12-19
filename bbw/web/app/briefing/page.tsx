import type { Metadata } from "next";
import Link from "next/link";
import { Footer, Masthead } from "@/components/Chrome";
import { AUDIT, AuditStatus, fmtDate, getFairness, getItems, getOwnGoals, getRegistry, inCategory, itemNations } from "@/lib/articles";

export const metadata: Metadata = { title: "The briefing" };

export default function BriefingPage() {
  const reg = getRegistry();
  const items = getItems();
  const built = Date.now();
  const recent = (days: number) => items.filter((i) => built - Date.parse(i.date) <= days * 86400000);
  const goals = getOwnGoals();
  const fair = getFairness();
  const nations = reg.areas.filter((a) => a.kind === "nation");
  return (
    <main>
      <Masthead compact date={fmtDate(new Date().toISOString())} />
      <section className="section-block">
        <p className="eyebrow">Counted, not guessed</p>
        <h1>The briefing</h1>
        <p className="intro-copy wide">Built from the newsroom's records when this page was published ({fmtDate(new Date(built).toISOString())}).
          Every number is a count of stories BBW has actually seen.</p>
        {[1, 7].map((d) => {
          const r = recent(d);
          return (
            <div key={d} className="brief-block">
              <h2>{d === 1 ? "Today" : "This week"}</h2>
              <dl className="counts">
                {(Object.keys(AUDIT) as AuditStatus[]).map((k) => <div key={k}><dt>{AUDIT[k].label}</dt><dd>{r.filter((i) => i.audit_status === k).length}</dd></div>)}
              </dl>
              <ul>{r.filter((i) => i.article).map((i) => <li key={i.id}><Link href={`/articles/${i.article}/`}>{i.headline}</Link>{i.demo ? " (fictional demonstration)" : ""}</li>)}</ul>
            </div>
          );
        })}
        <div className="brief-block">
          <h2>Fairness so far</h2>
          <p>{fair.problems} problems found, {fair.credits} fair cops, {fair.overturned} of our own findings overturned by our Skeptic, {goals.length} changes of mind on the record.</p>
        </div>
        <div className="brief-block">
          <h2>Coverage gaps</h2>
          <p className="small-note">Subjects with no checked story from a nation yet. A gap means we have not looked, not that nothing happened.</p>
          <table className="gap-table">
            <thead><tr><th scope="col">Subject</th>{nations.map((n) => <th scope="col" key={n.id}>{n.name}</th>)}</tr></thead>
            <tbody>{reg.categories.map((c) => (
              <tr key={c.id}><th scope="row"><Link href={`/${c.id}/`}>{c.nav}</Link></th>
                {nations.map((n) => {
                  const k = items.filter((i) => i.article && inCategory(i, c.id) && itemNations(i, reg.areas).includes(n.id)).length;
                  return <td key={n.id} className={k ? "" : "gap"}>{k || "gap"}</td>;
                })}</tr>))}</tbody>
          </table>
        </div>
      </section>
      <Footer />
    </main>
  );
}
