import type { Metadata } from "next";
import Link from "next/link";
import { Footer, Masthead } from "@/components/Chrome";
import { fmtDate, getItems, getRegistry, itemNations } from "@/lib/articles";

export const metadata: Metadata = { title: "Regions" };

export default function RegionsPage() {
  const reg = getRegistry();
  const items = getItems();
  const top = reg.areas.filter((a) => a.kind === "uk" || a.kind === "nation");
  return (
    <main>
      <Masthead compact current="regions" date={fmtDate(new Date().toISOString())} />
      <section className="section-block">
        <p className="eyebrow">One UK-wide newsroom</p>
        <h1>Regions</h1>
        <p className="intro-copy wide">Every story has a subject and, separately, a place: UK-wide, one or more nations, and where it matters a
          region, city or council. So you can read Scottish health, Welsh education or housing across the whole UK.</p>
        <div className="nation-cards">
          {top.map((n) => {
            const here = items.filter((i) => itemNations(i, reg.areas).includes(n.id));
            const subjects = new Set(here.map((i) => i.primary_category));
            return (
              <Link className="nation-card" key={n.id} href={`/regions/${n.id}/`}>
                <h2>{n.name}</h2>
                <p>{here.filter((i) => i.article).length} checked · {here.filter((i) => !i.article).length} waiting</p>
                <p className="small-note">{subjects.size} of {reg.categories.length} subjects covered</p>
              </Link>
            );
          })}
        </div>
      </section>
      <Footer />
    </main>
  );
}
