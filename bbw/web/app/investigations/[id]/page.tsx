import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Footer, Masthead } from "@/components/Chrome";
import { AuditTag } from "@/components/Cards";
import { ASSESSMENTS, LABELS, fmtDate, getInvestigations, getRegistry } from "@/lib/articles";

type Props = { params: Promise<{ id: string }> };
export const dynamicParams = false;
export function generateStaticParams() {
  return getInvestigations().map((v) => ({ id: v.id }));
}
export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const { id } = await params;
  return { title: getInvestigations().find((v) => v.id === id)?.title ?? "Investigation" };
}

export default async function InvestigationPage({ params }: Props) {
  const { id } = await params;
  const v = getInvestigations().find((x) => x.id === id);
  if (!v) notFound();
  const reg = getRegistry();
  const name = (a: string) => reg.areas.find((x) => x.id === a)?.name ?? a;
  return (
    <main>
      <Masthead compact current="investigations" date={fmtDate(v.published_at)} />
      <article className="article-page">
        <div className="article-kicker">{v.demo && <span className="tag tag-demo">Fictional demonstration</span>}<span>Investigation</span></div>
        <h1>{v.title}</h1>
        <p className="article-deck">{v.question}</p>
        {v.demo && <div className="demo-banner"><b>Demonstration.</b> The stories, places and documents here are fictional.</div>}
        <div className="inv-grid">
          {v.stories.map((s) => (
            <section key={s.id} className="inv-col" aria-label={s.original_headline}>
              <p className="eyebrow">{s.areas.map(name).join(", ")}</p>
              <AuditTag s={s.audit_status} demo={v.demo} />
              <h2><Link href={`/articles/${s.id}/`}>{s.bbw_headline ?? s.original_headline}</Link></h2>
              <p className="was">Originally: “{s.original_headline}”</p>
              <p><b>{s.problems}</b> {s.problems === 1 ? "problem" : "problems"} · <b>{s.credits}</b> {s.credits === 1 ? "fair cop" : "fair cops"}</p>
              <ul className="inv-findings">
                {s.findings.map((f, i) => (
                  <li key={i} className={f.polarity === "credit" ? "credit" : ""}>
                    <b>{ASSESSMENTS.find((a) => a.key === f.assessment)?.name}</b>{f.label ? ` · ${LABELS[f.label] ?? f.label}` : ""}
                    {f.skeptic && f.skeptic !== "upheld" ? ` · Skeptic: ${f.skeptic}` : ""}<br />{f.finding}
                  </li>
                ))}
              </ul>
            </section>
          ))}
        </div>
        <p className="small-note">Every line above comes from the published analysis of each story. An investigation adds the question and
          the side-by-side reading; it cannot add findings the newsroom's gates did not pass.</p>
      </article>
      <Footer />
    </main>
  );
}
