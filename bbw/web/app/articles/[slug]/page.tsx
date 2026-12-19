import type { Metadata } from "next";
import Link from "next/link";
import { notFound } from "next/navigation";
import { Footer, Masthead } from "@/components/Chrome";
import { StatusTag } from "@/components/Cards";
import { ASSESSMENTS, AUDIT, BASIS, LABELS, STATUS, fmtDate, fmtTime, getArticle, getRegistry, getSummaries } from "@/lib/articles";

type Props = { params: Promise<{ slug: string }> };

export function generateStaticParams() {
  return getSummaries().map((a) => ({ slug: a.id }));
}

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const a = getArticle((await params).slug);
  return { title: a?.bbw.headline ?? a?.original.headline ?? "Article not found" };
}

function Chip({ id }: { id: string }) {
  return id.startsWith("e") ? <a className="chip" href={`#${id}`}>{id}</a> : <span className="chip chip-claim">{id}</span>;
}

export default async function ArticlePage({ params }: Props) {
  const a = getArticle((await params).slug);
  if (!a) notFound();
  const st = STATUS[a.status];
  const reg = getRegistry();
  const cl = a.classification;
  const cat = (id: string) => reg.categories.find((c) => c.id === id);
  const area = (id: string) => reg.areas.find((x) => x.id === id)?.name ?? id;
  const m = a.measurements as Record<string, any>;
  return (
    <main>
      <Masthead compact date={fmtDate(a.published_at)} />
      <article className="article-page">
        <div className="article-kicker"><StatusTag s={a.status} demo={a.demo} /><span><Link href={`/${cl.primary_category}/`}>{cat(cl.primary_category)?.nav}</Link></span><span>Revision {a.rev}</span></div>
        <h1>{a.bbw.headline ?? a.original.headline}</h1>
        <p className="article-deck">{st.note}</p>
        <div className="article-byline article-byline-large">
          <span>BBW Newsroom (automated)</span><span>{fmtDate(a.published_at)}</span><span>{a.read_minutes} min read</span>
          <span>Last verified {fmtTime(a.published_at)}</span>
        </div>
        <dl className="classify" aria-label="How this story is filed">
          <div><dt>Audit status</dt><dd>{AUDIT[a.audit_status].label}</dd></div>
          <div><dt>Subject</dt><dd><Link href={`/${cl.primary_category}/`}>{cat(cl.primary_category)?.name}</Link>
            {cl.secondary_categories.length > 0 && <> (also {cl.secondary_categories.map((c, i) => <span key={c}>{i ? ", " : ""}<Link href={`/${c}/`}>{cat(c)?.name}</Link></span>)})</>}</dd></div>
          {cl.subtopics.length > 0 && <div><dt>Topics</dt><dd>{cl.subtopics.map((t) => reg.categories.flatMap((c) => c.children).find((x) => x.id === t)?.name ?? t).join(", ")}</dd></div>}
          <div><dt>Where</dt><dd>{cl.areas.map((x, i) => <span key={x}>{i ? ", " : ""}<Link href={`/regions/${x}/`}>{area(x)}</Link></span>)}{cl.places.length ? ` · ${cl.places.join(", ")}` : ""}</dd></div>
          <div><dt>Source</dt><dd>{a.source.name}</dd></div>
        </dl>
        {a.demo && (
          <div className="demo-banner"><b>Demonstration.</b> This story, its people, places and documents are fictional. It shows how
            a BBW analysis works; it is not an assessment of any real BBC article.</div>
        )}

        <div className="compare">
          <section id="original" className="cmp cmp-orig">
            <span className="source-label">{a.demo ? "The original (fictional demonstration)" : "The BBC version"}</span>
            <h2>{a.original.headline}</h2>
            {a.demo ? <p className="small-note">No real article: demonstration text.</p> :
              <p><a className="text-link" href={a.original.url}>Read the original on the BBC website <span>↗</span></a></p>}
            <p className="small-note">First archived {fmtTime(a.original.first_archived)} · {a.original.versions_seen} version(s) seen · analysed version {a.original.analysed_version}.
              We keep the original privately as published so later corrections can be tracked; we show only short excerpts here.</p>
          </section>
          <section id="bbw-version" className="cmp cmp-bbw">
            <span className="source-label">The BBW version</span>
            <h2>{a.bbw.headline ?? "Withheld"}</h2>
            {a.bbw.sentences.map((s, i) => (
              <p className="body-copy" key={i}>{s.text} {s.from.map((x) => <Chip key={x} id={x} />)}</p>
            ))}
            {a.bbw.uncertain.length > 0 && (
              <div className="unknowns"><b>Still unknown</b><ul>{a.bbw.uncertain.map((u) => <li key={u}>{u}</li>)}</ul></div>
            )}
          </section>
        </div>

        <div className="article-layout">
          <aside className="article-aside">
            <p className="eyebrow">In this analysis</p>
            {a.bbw.changes.length > 0 && <a href="#changes">What we changed</a>}
            <a href="#findings">What we found</a>
            {a.overruled.length > 0 && <a href="#skeptic">The Skeptic objected</a>}
            <a href="#numbers">Measurements</a>
            <a href="#evidence">Sources & evidence</a>
            <a href="#audit">Audit trail</a>
          </aside>
          <div className="article-body">
            {a.bbw.changes.length > 0 && (
              <section id="changes" className="article-section">
                <p className="eyebrow">What we changed and why</p>
                <h2>Original wording, BBW wording</h2>
                <div className="changes">
                  {a.bbw.changes.map((c, i) => (
                    <div className="change" key={i}>
                      <p className="ch-old"><s>{c.original}</s></p>
                      <p className="ch-new">{c.bbw}</p>
                      <p className="ch-why">{c.why} <span className="chip chip-claim">{c.finding}</span></p>
                    </div>
                  ))}
                </div>
              </section>
            )}

            <section id="findings" className="article-section">
              <p className="eyebrow">Editorial audit</p>
              <h2>What we found</h2>
              {ASSESSMENTS.map(({ key, name, sub }) => {
                const fs = a.findings.filter((f) => f.assessment === key);
                if (!fs.length) return null;
                return (
                  <div className="assess" key={key}>
                    <h3 className="assess-h">{name}<small>{sub}</small></h3>
                    {fs.map((f) => (
                      <div className={`finding-card ${f.polarity}`} key={f.id}>
                        <div className="fc-meta">
                          <span className={`pill ${f.polarity}`}>{f.polarity === "credit" ? "Fair cop: the BBC got this right" : `Problem · ${f.severity}`}</span>
                          {f.label && <span className={`pill lbl-${f.label}`}>{LABELS[f.label] ?? f.label}</span>}
                          <span>confidence {f.confidence}</span>
                          <span className="basis">{BASIS[f.basis]}</span>
                        </div>
                        {f.excerpt && <blockquote>“{f.excerpt}”</blockquote>}
                        <p>{f.finding}</p>
                        {f.suggested && <p className="plainer"><b>Plainer:</b> {f.suggested}</p>}
                        {f.evidence.length > 0 && <p className="small-note">Evidence: {f.evidence.map((e) => <Chip key={e} id={e} />)}</p>}
                        {f.uncertain && <p className="small-note">Still uncertain: {f.uncertain}</p>}
                        {f.skeptic.verdict && (
                          <details><summary>Our Skeptic: {f.skeptic.verdict}</summary><p>{f.skeptic.argument}</p>
                            {f.skeptic.note && <p className="small-note">{f.skeptic.note}</p>}</details>
                        )}
                      </div>
                    ))}
                  </div>
                );
              })}
              {!a.findings.length && <p className="body-copy">Our agents found nothing they could support with evidence. That counts as a result.</p>}
            </section>

            {a.overruled.length > 0 && (
              <section id="skeptic" className="article-section">
                <p className="eyebrow">BBW disagreeing with itself</p>
                <h2>The Skeptic objected</h2>
                <p className="small-note">Findings our Auditor made and our Skeptic overturned. We drop them from the verdict and show them so you can judge.</p>
                {a.overruled.map((o, i) => (
                  <div className="finding-card overruled" key={i}>
                    <p><s>{o.finding}</s></p><p><b>Skeptic:</b> {o.argument}</p>
                    <p className="small-note">Overturned on: {o.basis}{o.judge ? `. Checked by a separate judge: ${o.judge}` : ""}</p>
                  </div>
                ))}
              </section>
            )}

            <section id="numbers" className="article-section">
              <p className="eyebrow">Indicators, not verdicts</p>
              <h2>By the numbers</h2>
              <p className="small-note">These counts describe the text. None of them proves bias: a loaded word can be accurate,
                an unquoted group can be fairly summarised, and the number of voices says nothing about whose evidence is good.</p>
              <div className="figs">
                <div><b>{a.coverage.with_evidence}/{a.coverage.worthy}</b><span>check-worthy claims with usable evidence</span></div>
                <div><b>{m.problems}</b><span>problems</span></div>
                <div><b>{m.credits}</b><span>fair cops</span></div>
                <div><b>{m.overturned}</b><span>overturned by our Skeptic</span></div>
                <div><b>{m.attributed}/{m.sentences}</b><span>sentences with attribution</span></div>
                <div><b>{m.unattributed_with_numbers}</b><span>sentences with numbers but no source</span></div>
                <div><b>{m.loaded_hits}</b><span>loaded-word hints (not verdicts)</span></div>
              </div>
              <p className="small-note">Claims by type: {Object.entries(m.claims_by_type ?? {}).map(([k, v]) => `${k} ${v}`).join(", ") || "none"}.
                Fact checks: {Object.entries(m.checks_by_result ?? {}).map(([k, v]) => `${LABELS[k] ?? k} ${v}`).join(", ") || "none"}.
                We never combine these into one number.</p>
            </section>

            <section id="evidence" className="article-section">
              <p className="eyebrow">Evidence trail</p>
              <h2>Sources & evidence</h2>
              <div className="source-list">
                {a.evidence.map((e) => (
                  <div className="source-item" id={e.id} key={e.id}>
                    <span className="source-number">{e.id}</span>
                    <span>
                      {a.demo ? <b>{e.title}</b> : <a href={e.url}><b>{e.title}</b></a>}
                      <small>{e.authority}{e.doc_date ? ` · dated ${e.doc_date}` : ""} · fetched {fmtTime(e.fetched_at)} · fingerprint {e.sha256}</small>
                      {e.uses.map((u, i) => <small key={i}>{u.claim}: {u.label ? (LABELS[u.label] ?? u.label.toLowerCase()) : ""} “{u.snippet}”</small>)}
                    </span>
                  </div>
                ))}
                {!a.evidence.length && <p className="small-note">No external documents were cited.</p>}
              </div>
            </section>

            <section id="audit" className="article-section">
              <p className="eyebrow">How this page was made</p>
              <h2>Audit trail</h2>
              <p className="small-note">Models: {a.audit.models.join(", ")}. Items thrown out by our gates: {a.audit.rejected}
                {a.audit.rejected_reasons.length ? ` (${a.audit.rejected_reasons.join(", ")})` : ""}.</p>
              <details><summary>Claims the Reader found ({a.claims.filter((c) => c.grounded).length} of {a.claims.length} grounded in the original)</summary>
                <ul className="audit">{a.claims.map((c) => (
                  <li key={c.id}><b>{c.id}</b> {c.text} <span className="small-note">({c.type}{c.attributed_to ? `, ${c.attributed_to}` : ""}; sentences {c.sentences.join(", ") || "none"})
                    {c.grounded ? "" : ` · not usable: ${c.ground_problem}`}</span></li>))}</ul>
              </details>
              <ol className="audit">
                {a.audit.log.map((l, i) => <li key={i}><b>{l.agent}</b> {l.msg}</li>)}
              </ol>
              <p className="small-note">Revisions: {a.revisions.map((r) => `r${r.rev} ${fmtTime(r.t)} (${r.reason})`).join("; ")}.
                Old revisions stay on the record: <Link href="/sources/#own-goals">Our own goals</Link>.</p>
            </section>
          </div>
        </div>
        <div className="disclosure">
          <b>Transparency note</b>
          <p>AI-generated analysis. Every finding quotes the exact words it is about and cites only documents our system fetched itself.
            Allegations stay attributed. If we got something wrong, the correction will appear on this page as a new revision.</p>
        </div>
      </article>
      <Footer />
    </main>
  );
}
