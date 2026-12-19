import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Footer, Masthead } from "@/components/Chrome";
import { ItemRow } from "@/components/Cards";
import Feed from "@/components/Feed";
import { fmtDate, getItems, getRegistry, inCategory, itemNations, nationOf } from "@/lib/articles";

type Props = { params: Promise<{ area: string[] | string }> };
const key = (p: string[] | string) => (Array.isArray(p) ? p.join("/") : p);
export const dynamicParams = false;
export function generateStaticParams() {
  return getRegistry().areas.map((a) => ({ area: a.id.split("/") }));
}
export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const id = decodeURIComponent(key((await params).area));
  const a = getRegistry().areas.find((x) => x.id === id);
  return { title: a?.name ?? "Region" };
}

export default async function AreaPage({ params }: Props) {
  const id = decodeURIComponent(key((await params).area));
  const reg = getRegistry();
  const area = reg.areas.find((a) => a.id === id);
  if (!area) notFound();
  const all = getItems();
  const items = area.kind === "region" ? all.filter((i) => i.areas.includes(id))
    : all.filter((i) => itemNations(i, reg.areas).includes(id) || i.areas.includes(id));
  const parent = reg.areas.find((a) => a.id === area.parent);
  const children = reg.areas.filter((a) => a.parent === id && a.kind === "region");
  const sources = reg.sources.filter((s) => s.role === "audited" && s.areas.includes(area.kind === "region" ? nationOf(id, reg.areas) : id));
  return (
    <main>
      <Masthead compact current="regions" date={fmtDate(new Date().toISOString())} />
      <section className="section-block cat-head">
        <p className="eyebrow">{parent ? <Link href={`/regions/${parent.id}/`}>{parent.name}</Link> : "Regions"}</p>
        <h1>{area.name}</h1>
        {children.length > 0 && <ul className="chips" aria-label="Regions">{children.map((c) => <li key={c.id}><Link href={`/regions/${c.id}/`}>{c.name}</Link></li>)}</ul>}
        <p className="small-note">BBC feeds for this area: {sources.length ? sources.map((s) => `${s.name}${s.enabled ? "" : " (registered, not yet polled)"}`).join(", ") : "none of its own; stories come from UK-wide and subject feeds"}.</p>
      </section>
      <section className="section-block" aria-labelledby="subj-h">
        <div className="section-heading"><div><p className="eyebrow">By subject</p><h2 id="subj-h">{area.name}, subject by subject</h2></div></div>
        <div className="subject-grid">
          {reg.categories.map((c) => {
            const here = items.filter((i) => inCategory(i, c.id));
            return (
              <div key={c.id} className={`subject-cell${here.length ? "" : " empty"}`}>
                <h3><Link href={`/${c.id}/`}>{c.nav}</Link></h3>
                {here.length ? here.slice(0, 2).map((it) => <ItemRow key={it.id} it={it} cats={reg.categories} areas={reg.areas} />)
                  : <p className="gap-note">Coverage gap: no story yet.</p>}
              </div>
            );
          })}
        </div>
      </section>
      <section className="section-block" aria-labelledby="all-h">
        <div className="section-heading"><div><p className="eyebrow">Everything</p><h2 id="all-h">All stories from {area.name}</h2></div></div>
        <Feed items={items} cats={reg.categories} areas={reg.areas} fixedArea={id} idp="area" />
      </section>
      <Footer />
    </main>
  );
}
