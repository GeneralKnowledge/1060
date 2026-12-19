import type { Metadata } from "next";
import { Footer, Masthead } from "@/components/Chrome";
import Feed from "@/components/Feed";
import { fmtDate, getItems, getRegistry } from "@/lib/articles";

export const metadata: Metadata = { title: "All stories" };

export default function ArticlesPage() {
  const reg = getRegistry();
  return (
    <main>
      <Masthead compact date={fmtDate(new Date().toISOString())} />
      <section className="section-block">
        <div className="section-heading"><div><p className="eyebrow">Search the archive</p><h2>All stories</h2></div></div>
        <p className="intro-copy wide">Everything the newsroom has seen, checked or still waiting. Filter by nation, region, subject, source,
          date and audit status.</p>
        <Feed items={getItems()} cats={reg.categories} areas={reg.areas} idp="all" />
      </section>
      <Footer />
    </main>
  );
}
