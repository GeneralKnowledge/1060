import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Footer, Masthead } from "@/components/Chrome";
import { ItemRow } from "@/components/Cards";
import Feed from "@/components/Feed";
import { AUDIT, AuditStatus, fmtDate, getInvestigations, getItems, getRegistry, inCategory, itemNations } from "@/lib/articles";

type Props = { params: Promise<{ category: string }> };
export const dynamicParams = false;
export function generateStaticParams() {
  return getRegistry().categories.map((c) => ({ category: c.id }));
}
export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { category } = await params;
  const c = getRegistry().categories.find((x) => x.id === category);
  return { title: c?.name ?? "Subject" };
}

export default async function CategoryPage({ params }: Props) {
  const id = (await params).category;
  const reg = getRegistry();
  const cat = reg.categories.find((c) => c.id === id);
  if (!cat) notFound();
  const items = getItems().filter((it) => inCategory(it, id));
  const counts = Object.keys(AUDIT).map((k) => [k, items.filter((i) => i.audit_status === k).length] as [AuditStatus, number]);
  const nations = reg.areas.filter((a) => a.kind === "uk" || a.kind === "nation");
  const invs = getInvestigations().filter((v) => v.primary_category === id || v.stories.some((s) => items.some((i) => i.article === s.id)));
  const bbc = reg.sources.filter((s) => s.role === "audited" && s.categories.includes(id));
  const evidence = reg.sources.filter((s) => s.role === "evidence" && s.categories.includes(id));
  return (
    <main>
      <Masthead compact current={id} date={fmtDate(new Date().toISOString())} />
      <section className="section-block cat-head">
        <p className="eyebrow">Subject</p>
        <h1>{cat.name}</h1>
        <p className="intro-copy wide">{cat.description}</p>
        <ul className="chips" aria-label="Subtopics">{cat.children.map((s) => <li key={s.id}>{s.name}</li>)}</ul>
        <dl className="counts" aria-label="Audit status of stories in this subject">
          {counts.map(([k, n]) => <div key={k}><dt>{AUDIT[k].label}</dt><dd>{n}</dd></div>)}
        </dl>
        <p className="small-note">Counts are every story in this subject that the newsroom has seen, primary or secondary. A story has one
          primary subject and up to three secondary ones, so it can appear on more than one subject page.</p>
      </section>

      <section className="section-block" aria-labelledby="compare-h">
        <div className="section-heading"><div><p className="eyebrow">One subject, four nations</p><h2 id="compare-h">{cat.nav} across the UK</h2></div></div>
        <div className="nation-grid">
          {nations.map((n) => {
            const here = items.filter((i) => itemNations(i, reg.areas).includes(n.id));
            return (
              <div className="nation-col" key={n.id}>
                <h3><Link href={`/regions/${n.id}/`}>{n.name}</Link></h3>
                {here.length ? here.slice(0, 4).map((it) => <ItemRow key={it.id} it={it} cats={reg.categories} areas={reg.areas} />)
                  : <p className="gap-note">Nothing in this subject from {n.name} yet. This is a gap in our coverage, not a sign that nothing happened.</p>}
              </div>
            );
          })}
        </div>
      </section>

      <section className="section-block" aria-labelledby="latest-h">
        <div className="section-heading"><div><p className="eyebrow">Latest</p><h2 id="latest-h">All {cat.nav.toLowerCase()} stories</h2></div></div>
        <Feed items={items} cats={reg.categories} areas={reg.areas} fixedCategory={id} idp={`cat-${id}`} />
      </section>

      <section className="section-block" aria-labelledby="inv-h">
        <div className="section-heading"><div><p className="eyebrow">Deeper</p><h2 id="inv-h">Investigations</h2></div></div>
        {invs.length ? invs.map((v) => (
          <p key={v.id} className="inv-line">{v.demo && <span className="tag tag-demo">Fictional demonstration</span>} <Link href={`/investigations/${v.id}/`}>{v.title}</Link> · {v.stories.length} stories</p>
        )) : <p className="small-note">No investigation in this subject yet.</p>}
      </section>

      <section className="section-block" aria-labelledby="src-h">
        <div className="section-heading"><div><p className="eyebrow">Where we look</p><h2 id="src-h">Sources for {cat.nav.toLowerCase()}</h2></div></div>
        <div className="src-cols">
          <div><h3>BBC coverage we audit</h3>
            <ul>{bbc.map((s) => <li key={s.id}>{s.name} {s.enabled ? "" : <small>(registered, not yet polled)</small>}</li>)}
              <li>BBC News: UK and the four nation feeds (all subjects)</li></ul></div>
          <div><h3>Evidence we check against</h3>
            <ul>{evidence.map((s) => <li key={s.id}>{s.name} <small>({s.authority}{s.areas.includes("uk") ? "" : `, ${s.areas.map((a) => reg.areas.find((x) => x.id === a)?.name ?? a).join(", ")}`})</small></li>)}</ul></div>
          <div><h3>Other reporting</h3>
            <ul><li>Other UK outlets' headlines on the same story, via GDELT (headline and link only; BBW does not fetch their pages)</li></ul></div>
        </div>
        <p className="small-note"><Link href="/sources/#registry">What BBW may do with each source</Link></p>
      </section>
      <Footer />
    </main>
  );
}
