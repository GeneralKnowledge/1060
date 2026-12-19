import Link from "next/link";
import { Footer, Masthead } from "@/components/Chrome";
import { StatusTag, StoryCard } from "@/components/Cards";
import { SECTIONS, STATUS, fmtDate, getFairness, getSummaries } from "@/lib/articles";

export default function HomePage() {
  const all = getSummaries();
  const lead = all[0];
  const fair = getFairness();
  const today = fmtDate(new Date().toISOString());
  return (
    <main>
      <Masthead date={today} />
      <section className="intro-row">
        <div>
          <p className="eyebrow">A second reading of the day's reporting</p>
          <h1>Read the story.<br /><em>Then read the evidence.</em></h1>
        </div>
        <p className="intro-copy">
          BBW takes BBC UK News stories, splits them into claims, checks the claims against independent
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
            <div className="meta-line"><span className="tag">Top story</span><span>{SECTIONS[lead.section]}</span><StatusTag s={lead.status} demo={lead.demo} /></div>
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
          <span className="section-note">{all.length} stories checked</span>
        </div>
        <div className="story-grid">
          {all.slice(1).map((a, i) => <StoryCard key={a.id} a={a} i={i + 1} />)}
          <div className="coming-card">
            <span className="coming-icon">＋</span>
            <p className="eyebrow">The newsroom runs on its own</p>
            <h3>New stories appear here as the agents finish them.</h3>
            <p>Politics, economy and society coverage follows once UK News runs cleanly.</p>
          </div>
        </div>
      </section>

      <section className="fair-band">
        <div><p className="eyebrow">Keeping ourselves honest</p><h2>Are we just bashing the BBC?</h2></div>
        <div className="fair-figs">
          <div><b>{fair.problems}</b><span>problems found</span></div>
          <div><b>{fair.credits}</b><span>fair cops: the BBC got it right</span></div>
          <div><b>{fair.overturned}</b><span>of our findings overturned by our own Skeptic</span></div>
        </div>
        <Link className="text-link" href="/about/#fairness">How we check ourselves <span>↗</span></Link>
      </section>

      <section className="method-band" id="method">
        <div><p className="eyebrow">Not another opinion feed</p><h2>Show your working.</h2></div>
        <p>
          Every finding names the exact words it is about and the evidence behind it. There is no overall
          bias score. Our own changes of mind stay on the record.
        </p>
        <Link className="text-link" href="/about/">How the newsroom works <span>↗</span></Link>
      </section>
      <Footer />
    </main>
  );
}
