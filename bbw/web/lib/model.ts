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
export type Classification = {
  primary_category: string; secondary_categories: string[]; subtopics: string[]; areas: string[]; nations: string[]; places: string[];
};
export type SourceRef = { id: string; name: string; publisher: string };
export type Article = {
  id: string; rev: number; demo: boolean; section: string; status: Status; published_at: string; read_minutes: number;
  audit_status: AuditStatus; uncertain_why: string | null; classification: Classification; source: SourceRef;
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
export type Summary = Pick<Article, "id" | "rev" | "demo" | "section" | "status" | "audit_status" | "published_at" | "read_minutes" | "classification" | "source"> & {
  original_headline: string; bbw_headline: string | null; problems: number; credits: number; overturned: number; lead: string;
};

export type AuditStatus = "awaiting_analysis" | "under_review" | "published" | "insufficient_evidence" | "withheld" | "failed";
export const AUDIT: Record<AuditStatus, { label: string; note: string }> = {
  awaiting_analysis: { label: "Awaiting analysis", note: "Found by our scout. Nobody, human or machine, has checked it yet." },
  under_review: { label: "Under review", note: "The newsroom is working on it." },
  published: { label: "Published", note: "Our analysis passed every gate and is published." },
  insufficient_evidence: { label: "Insufficient evidence", note: "Published, but we could not find evidence for enough of the key claims to settle them." },
  withheld: { label: "Withheld", note: "Our own checks failed, so no rewrite is published. The audit trail says why." },
  failed: { label: "Analysis failed", note: "A technical failure stopped the analysis after several attempts; the record is kept." }
};

// Registry types (bbw/bbw/data, exported by the newsroom as api/registry.json)
export type Category = { id: string; name: string; nav: string; description: string; main_nav: boolean;
  children: { id: string; name: string; keywords: string[] }[] };
export type Area = { id: string; name: string; kind: "uk" | "nation" | "region"; parent: string | null };
export type Source = { id: string; name: string; publisher: string; role: "audited" | "comparison" | "evidence"; kind: string;
  url?: string; hosts?: string[]; areas: string[]; categories: string[]; enabled: boolean; authority?: string;
  permissions: Record<string, string | boolean> };
export type Registry = { categories: Category[]; areas: Area[]; sources: Source[] };

// One row in any feed: an analysed story, or one still waiting.
export type Item = {
  id: string; headline: string; original_headline: string; url: string; article: string | null; audit_status: AuditStatus;
  status: Status | null; demo: boolean; primary_category: string; categories: string[]; areas: string[]; places: string[];
  subtopics: string[]; source: string; date: string; provisional: boolean; problems: number | null; credits: number | null; lead: string;
};
export type Investigation = {
  id: string; title: string; question: string; primary_category: string; areas: string[]; demo: boolean; published_at: string;
  stories: { id: string; original_headline: string; bbw_headline: string | null; status: Status; audit_status: AuditStatus; areas: string[];
    problems: number; credits: number; findings: { assessment: Assessment; polarity: string; finding: string; label: string | null; skeptic: string | null }[] }[];
};

// Legacy section labels (category ids map through the registry).
export const SECTIONS: Record<string, string> = {};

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
