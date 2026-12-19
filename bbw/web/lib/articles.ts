// Reads the newsroom's published JSON (see bbw/export.py). Build-time only.
import fs from "node:fs";
import path from "node:path";

import type { Article, Summary } from "./model";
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

