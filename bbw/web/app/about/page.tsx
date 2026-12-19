import type { Metadata } from "next";
import { Footer, Masthead } from "@/components/Chrome";
import { ASSESSMENTS, fmtDate, getFairness } from "@/lib/articles";

export const metadata: Metadata = { title: "About BBW" };

const AGENTS = [
  ["Scout", "Watches the BBC UK News feed, spots new stories and changes to old ones."],
  ["Reader", "Splits a story into sentences, quotes, numbers and claims, and marks which claims are worth checking."],
  ["Researcher", "Looks for primary sources and official figures. It can only cite documents the system fetched itself."],
  ["Auditor", "Assesses the reporting on six questions, and gives credit where the evidence backs the BBC."],
  ["Skeptic", "Tries to disprove every finding, and can search for counter-evidence. Overturned findings are shown, struck through."],
  ["Writer", "Writes the BBW version in its own words from the checked claims. Every sentence names its sources."],
  ["Verifier", "Mechanical gates (no invented numbers, names or quotes; attributions kept; no copying) then a meaning check."],
  ["Desk", "Decides: publish, publish with an uncertainty warning, publish the disagreement, or withhold."]
];

export default function AboutPage() {
  const f = getFairness();
  return (
    <main>
      <Masthead compact date={fmtDate(new Date().toISOString())} />
      <section className="intro-row">
        <div><p className="eyebrow">About BBW</p><h1>A newsroom of agents<br /><em>that has to show its working.</em></h1></div>
        <p className="intro-copy">BBW is a parody watchdog with a serious engine. The jokes are in the names. The analysis runs
          automatically, and automated gates, not a person, decide what gets published.</p>
      </section>
      <section className="section-block">
        <div className="section-heading"><div><p className="eyebrow">The newsroom</p><h2>Who does what</h2></div></div>
        <div className="agents">{AGENTS.map(([n, d]) => <div key={n}><h3>{n}</h3><p>{d}</p></div>)}</div>
      </section>
      <section className="section-block">
        <div className="section-heading"><div><p className="eyebrow">The method</p><h2>Six questions for every story</h2></div></div>
        <div className="agents">{ASSESSMENTS.map((x) => <div key={x.key}><h3>{x.name}</h3><p>{x.sub}</p></div>)}</div>
        <ul className="rules">
          <li>No overall bias score. Each finding stands on its own evidence.</li>
          <li>No invented sources: evidence exists only if we fetched it and the quoted words are in it.</li>
          <li>Allegations stay attributed unless independent evidence establishes them.</li>
          <li>Evidence sets the weight. We do not balance a well-evidenced claim with a weak one.</li>
          <li>We criticise the reporting, not the people in it.</li>
          <li>We keep the original as published, privately, and show only short excerpts with a link.</li>
        </ul>
      </section>
      <section className="fair-band" id="fairness">
        <div><p className="eyebrow">Keeping ourselves honest</p><h2>Are we just bashing the BBC?</h2></div>
        <div className="fair-figs">
          <div><b>{f.problems}</b><span>problems found</span></div>
          <div><b>{f.credits}</b><span>fair cops</span></div>
          <div><b>{f.overturned}</b><span>overturned by our Skeptic</span></div>
        </div>
        <p className="small-note">An auditor that only ever finds fault is broken. If fair cops stay near zero while the Skeptic rarely
          overturns anything, treat our findings with suspicion. Counts cover {f.articles} published stories, demonstrations included.</p>
      </section>
      <Footer />
    </main>
  );
}
