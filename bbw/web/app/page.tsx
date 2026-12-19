import Link from "next/link";
import { Footer, Masthead } from "@/components/Chrome";
import { ItemRow, StatusTag, StoryCard } from "@/components/Cards";
import { STATUS, fmtDate, getFairness, getInvestigations, getItems, getRegistry, getSummaries, inCategory, itemNations } from "@/lib/articles";

export default function HomePage() {
  const reg = getRegistry();
  const all = getSummaries();
  const items = getItems();
  const lead = all[0];
  const fair = getFairness();
  const invs = getInvestigations();
  const today = fmtDate(new Date().toISOString());
  const nations = reg.areas.filter((a) => a.kind === "uk" || a.kind === "nation");
  const catName = (id: string) => reg.categories.find((c) => c.id === id)?.nav ?? id;
  return (
    <main>
      <Masthead date={today} current="home" />
      <section className="intro-row">
        <div>
          <p className="eyebrow">A second reading of the day's UK reporting</p>
          <h1>Read the story.<br /><em>Then read the evidence.</em></h1>
        </div>
        <p className="intro-copy">
          BBW takes BBC stories from across the UK, splits them into claims, checks the claims against independent
          evidence, and rewrites the story in plain terms. When the BBC got it right, we say so.
        </p>
      </section>

      {lead && (
        <section className="lead-grid" aria-labelledby="lead-heading">
          <div className="lead-art" role="img" aria-label={`Status: ${STATUS[lead.status].stamp}`}>
            <div className="art-stamp">{STATUS[lead.status].stamp.split(" ").map((w) => <span key={w}>{w}</span>)}<b>↗</b></div>
            <div className="art-caption">{lead.problems} {lead.problems === 1 ? "problem" : "problems"} · {lead.credits} {lead.credits === 1 ? "fair cop" : "fair cops"} · {lead.overturned} overturned by our Skeptic</div>
            <div className="art-lines" />
          </div>
          <article className="lead-copy">
            <div className="meta-line"><span className="tag">Top story</span><span>{catName(lead.classification.primary_category)}</span><StatusTag s={lead.status} demo={lead.demo} /></div>
            <h2 id="lead-heading"><Link href={`/articles/${lead.id}/`}>{lead.bbw_headline ?? lead.original_headline}</Link></h2>
            <p className="was">Originally: “{lead.original_headline}”</p>
            <p className="standfirst">{lead.lead}</p>
            <div className="article-byline"><span>BBW Newsroom</span><span>{fmtDate(lead.published_at)}</span><span>{lead.read_minutes} min read</span></div>
            <Link className="text-link" href={`/articles/${lead.id}/`}>See what we changed and why <span>↗</span></Link>
          </article>
        </section>
      )}

      <section className="section-block" id="latest">
        <div className="section-heading">
          <div><p className="eyebrow">Fresh from the newsroom</p><h2>Latest analysis</h2></div>
          <span className="section-note">{all.length} stories checked · {items.length - all.length} waiting</span>
        </div>
        <div className="story-grid">
          {all.slice(1, 6).map((a, i) => <StoryCard key={a.id} a={a} i={i + 1} cats={reg.categories} />)}
        </div>
      </section>

      <section className="section-block" aria-labelledby="nations-h">
        <div className="section-heading"><div><p className="eyebrow">Regions</p><h2 id="nations-h">Across the UK</h2></div>
          <Link className="text-link" href="/regions/">All regions <span>↗</span></Link></div>
        <div className="nation-grid">
          {nations.map((n) => {
            const here = items.filter((i) => itemNations(i, reg.areas).includes(n.id));
            return (
              <div className="nation-col" key={n.id}>
                <h3><Link href={`/regions/${n.id}/`}>{n.name}</Link></h3>
                {here.slice(0, 2).map((it) => <ItemRow key={it.id} it={it} cats={reg.categories} areas={reg.areas} />)}
                {!here.length && <p className="gap-note">Nothing from {n.name} yet.</p>}
              </div>
            );
          })}
        </div>
      </section>

      <section className="section-block" aria-labelledby="subjects-h">
        <div className="section-heading"><div><p className="eyebrow">Subjects</p><h2 id="subjects-h">Every subject, counted</h2></div></div>
        <div className="subject-tiles">
          {reg.categories.map((c) => {
            const here = items.filter((i) => inCategory(i, c.id));
            return (
              <Link key={c.id} href={`/${c.id}/`} className="subject-tile">
                <b>{c.name}</b>
                <span>{here.filter((i) => i.article).length} checked · {here.filter((i) => !i.article).length} waiting</span>
              </Link>
            );
          })}
        </div>
      </section>

      {invs.length > 0 && (
        <section className="method-band" aria-labelledby="inv-h">
          <div><p className="eyebrow">Investigations</p><h2 id="inv-h">{invs[0].title}</h2></div>
          <p>{invs[0].question}{invs[0].demo ? " (Fictional demonstration.)" : ""}</p>
          <Link className="text-link" href={`/investigations/${invs[0].id}/`}>Read the investigation <span>↗</span></Link>
        </section>
      )}

      <section className="fair-band">
        <div><p className="eyebrow">Keeping ourselves honest</p><h2>Are we just bashing the BBC?</h2></div>
        <div className="fair-figs">
          <div><b>{fair.problems}</b><span>problems found</span></div>
          <div><b>{fair.credits}</b><span>fair cops: the BBC got it right</span></div>
          <div><b>{fair.overturned}</b><span>of our findings overturned by our own Skeptic</span></div>
        </div>
        <Link className="text-link" href="/about/#fairness">How we check ourselves <span>↗</span></Link>
      </section>
      <Footer />
    </main>
  );
}
