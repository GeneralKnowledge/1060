// Types and constants shared by server and client components (no Node imports).
export type Finding = {
  id: string; assessment: Assessment; polarity: "problem" | "credit"; excerpt: string | null;
  finding: string; suggested: string | null; label: string | null; severity: string; confidence: string;
  uncertain: string | null; evidence: string[]; basis: "evidence" | "text" | "interpretation";
  skeptic: { verdict: string | null; argument: string | null; note: string | null; article_excerpt: string | null; counter_evidence: string[] };
};
export type Assessment = "headline" | "evidence" | "attribution" | "context" | "language" | "framing";
export type Evidence = {
  id: string; url: string; title: string; kind: string; fetched_at: string; sha256: string; authority: string; doc_date: string | null;
  uses: { claim: string; label: string | null; snippet: string; note: string | null }[];
};
export type Article = {
  id: string; rev: number; demo: boolean; section: string; status: Status; published_at: string; read_minutes: number;
  revisions: { rev: number; t: string; status: string; reason: string }[];
  original: { headline: string; url: string; first_archived: string; versions_seen: number; analysed_version: number; source: string };
  bbw: { headline: string | null; sentences: { text: string; from: string[] }[];
         changes: { finding: string; original: string; bbw: string; why: string }[]; uncertain: string[] };
  claims: { id: string; text: string; type: string; attributed_to: string | null; sentences: string[]; grounded: boolean; ground_problem: string | null }[];
  coverage: { worthy: number; with_evidence: number };
  findings: Finding[];
  overruled: { assessment: string; finding: string; argument: string; basis: string; judge: string | null }[];
  measurements: Record<string, number | Record<string, number>>;
  evidence: Evidence[];
  audit: { models: string[]; log: { t: string; agent: string; msg: string }[]; rejected: number; rejected_reasons: string[] };
};
export type Status = "published" | "uncertain" | "disagreement" | "withheld";
export type Summary = Pick<Article, "id" | "rev" | "demo" | "section" | "status" | "published_at" | "read_minutes"> & {
  original_headline: string; bbw_headline: string | null; problems: number; credits: number; overturned: number; lead: string;
};

export const SECTIONS: Record<string, string> = { uk: "UK", politics: "Politics", economy: "Economy", society: "Society" };

export const STATUS: Record<Status, { stamp: string; label: string; note: string }> = {
  published: { stamp: "Checked", label: "Analysis complete", note: "Every finding below passed our evidence and citation checks." },
  uncertain: { stamp: "Partly checked", label: "Some questions open", note: "Some claims could not be settled with the evidence we could fetch. Findings marked Not enough info are open questions, not verdicts." },
  disagreement: { stamp: "Evidence disagrees", label: "Conflicting evidence", note: "Our sources point in different directions on at least one claim. We show the disagreement instead of picking a winner." },
  withheld: { stamp: "Withheld", label: "Rewrite withheld", note: "Our own checks failed, so we are not publishing a rewrite. The audit trail says why." }
};

export const ASSESSMENTS: { key: Assessment; name: string; sub: string }[] = [
  { key: "headline", name: "Headline Hygiene", sub: "Does the headline say what the story says?" },
  { key: "evidence", name: "The Reality Check", sub: "What independent evidence says about the facts." },
  { key: "attribution", name: "Source Control", sub: "Who said what, and whose voice is missing." },
  { key: "context", name: "The Missing Bits", sub: "Context that didn't make the cut." },
  { key: "language", name: "The Spin Cycle", sub: "Words doing more work than they should." },
  { key: "framing", name: "Cast List", sub: "Who gets cast as hero, villain or victim. Always an interpretation." }
];

export const LABELS: Record<string, string> = {
  SUPPORTED: "Supported", REFUTED: "Refuted", NOT_ENOUGH_INFO: "Not enough info", CONFLICTING: "Evidence conflicts"
};

export const fmtDate = (iso: string) =>
  new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "Europe/London" });
export const fmtTime = (iso: string) =>
  new Date(iso).toLocaleString("en-GB", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", timeZone: "Europe/London" });

export const BASIS: Record<string, string> = {
  evidence: "Based on cited evidence",
  text: "Judgement about the wording",
  interpretation: "Interpretation: reasonable people may read it differently"
};
