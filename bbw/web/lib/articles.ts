// Reads the newsroom's published JSON (see bbw/export.py). Build-time only.
import fs from "node:fs";
import path from "node:path";

import type { Area, Article, Investigation, Item, Registry, Summary } from "./model";
export * from "./model";

const API = path.join(process.env.BBW_CONTENT ?? path.join(process.cwd(), "content"), "api");
const read = <T,>(p: string, fallback: T): T => {
  try { return JSON.parse(fs.readFileSync(path.join(API, p), "utf8")) as T; } catch { return fallback; }
};

export const getSummaries = () => read<Summary[]>("articles.json", []);
export const getArticle = (id: string) => read<Article | null>(`articles/${id}.json`, null);
export const getAll = () => getSummaries().map((s) => getArticle(s.id)).filter((a): a is Article => !!a);
export const getFairness = () => read("fairness.json", { articles: 0, problems: 0, credits: 0, overturned: 0, updated: "" });
export const getOwnGoals = () =>
  read<{ t: string; story: string; rev: number; reason: string; status: string[]; dropped: string[]; added: string[] }[]>("own-goals.json", []);
export const getRegistry = () => read<Registry>("registry.json", { categories: [], areas: [], sources: [] });
export const getInvestigations = () => read<Investigation[]>("investigations.json", []);

type QueueRow = { id: string; headline: string; url: string; source: { name: string }; first_seen: string; audit_status: Item["audit_status"];
  article: string | null; demo: boolean; primary_category: string; categories: string[]; areas: string[]; places: string[]; classified_by: string };

/** Every story the newsroom knows, analysed or not, newest first. Analysed stories carry the Reader's
 *  classification; the others carry the feed's (marked provisional). */
export function getItems(): Item[] {
  const arts = new Map(getSummaries().map((a) => [a.id, a]));
  const rows = read<QueueRow[]>("stories.json", []);
  const items: Item[] = rows.map((r) => {
    const a = r.article ? arts.get(r.article) : undefined;
    const c = a?.classification;
    return {
      id: r.id, headline: a?.bbw_headline ?? r.headline, original_headline: r.headline, url: r.url, article: a ? a.id : null,
      audit_status: a?.audit_status ?? r.audit_status, status: a?.status ?? null, demo: r.demo || !!a?.demo,
      primary_category: c?.primary_category ?? r.primary_category, categories: c?.secondary_categories ?? r.categories,
      areas: c?.areas ?? r.areas, places: c?.places ?? r.places, subtopics: c?.subtopics ?? [],
      source: a?.source.name ?? r.source.name, date: a?.published_at ?? r.first_seen, provisional: !a,
      problems: a?.problems ?? null, credits: a?.credits ?? null, lead: a?.lead ?? ""
    };
  });
  return items.sort((x, y) => (x.date < y.date ? 1 : -1));
}

/** The nation an area belongs to ("uk" for UK-wide). */
export function nationOf(areaId: string, areas: Area[]): string {
  let a = areas.find((x) => x.id === areaId);
  while (a && a.kind === "region") a = areas.find((x) => x.id === a!.parent);
  return a?.id ?? "uk";
}
export const itemNations = (it: Item, areas: Area[]) => {
  const n = [...new Set(it.areas.map((a) => nationOf(a, areas)))];
  return n.length > 1 ? n.filter((x) => x !== "uk") : n;
};
export const inCategory = (it: Item, cat: string) => it.primary_category === cat || it.categories.includes(cat);
