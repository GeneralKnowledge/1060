import type { Metadata } from "next";
import Link from "next/link";
import { Footer, Masthead } from "@/components/Chrome";
import { fmtDate, getInvestigations, getRegistry } from "@/lib/articles";

export const metadata: Metadata = { title: "Investigations" };

export default function InvestigationsPage() {
  const reg = getRegistry();
  const invs = getInvestigations();
  return (
    <main>
      <Masthead compact current="investigations" date={fmtDate(new Date().toISOString())} />
      <section className="section-block">
        <p className="eyebrow">Deeper than one story</p>
        <h1>Investigations</h1>
        <p className="intro-copy wide">A subject page organises coverage. An investigation is BBW's deeper examination of one or more stories:
          it asks one question and answers it only from analyses that already passed the newsroom's gates.</p>
        {invs.length ? invs.map((v) => (
          <article className="item-row" key={v.id}>
            <div className="meta-line">{v.demo && <span className="tag tag-demo">Fictional demonstration</span>}
              <span>{reg.categories.find((c) => c.id === v.primary_category)?.name}</span>
              <span>{v.areas.map((a) => reg.areas.find((x) => x.id === a)?.name ?? a).join(", ")}</span><span>{fmtDate(v.published_at)}</span></div>
            <h3><Link href={`/investigations/${v.id}/`}>{v.title}</Link></h3>
            <p className="was">{v.question}</p>
          </article>
        )) : <p className="small-note">No investigations yet.</p>}
      </section>
      <Footer />
    </main>
  );
}
