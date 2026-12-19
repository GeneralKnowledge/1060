import type { Metadata } from "next";
import { Footer, Masthead } from "@/components/Chrome";
import { fmtDate, getSummaries } from "@/lib/articles";
import Archive from "./Archive";

export const metadata: Metadata = { title: "All articles" };

export default function ArticlesPage() {
  return (
    <main>
      <Masthead compact date={fmtDate(new Date().toISOString())} />
      <section className="section-block">
        <div className="section-heading"><div><p className="eyebrow">The archive</p><h2>All articles</h2></div></div>
        <Archive items={getSummaries()} />
      </section>
      <Footer />
    </main>
  );
}
