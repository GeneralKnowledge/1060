# BBW — British Broadcasting Watch

A modern, cream-coloured Next.js starter for the BBW publication website.

## Included

- Responsive homepage with editorial masthead, navigation, lead story and latest analysis cards.
- Dynamic article route at `/articles/[slug]`.
- Article layout with source material, BBW rewrite, findings and evidence trail.
- Demonstration content is explicitly labelled and does not represent a real BBC article.
- Central article data model in `lib/articles.ts`.

## Run locally

Requires Node.js 20.9 or newer.

```bash
npm install
npm run dev
```

Open http://localhost:3000.

## Add an article

Add an object to `articles` in `lib/articles.ts`. Each article has a slug, category, title, standfirst, source summary, rewrite paragraphs, findings and sources. The homepage and article route read from the same data.

## Next integration steps

1. Replace the in-memory article list with PostgreSQL.
2. Add a newsroom ingestion API that creates article records.
3. Store source URLs, timestamps, extracted claims and evidence records separately.
4. Add article status and revision history (`draft`, `published`, `updated`, `withdrawn`).
5. Add automated publication only after the newsroom quality gates pass.
6. Add a public corrections and methodology page.

## Editorial and legal safeguards

- Do not present demonstration material as real reporting.
- Store source links and the exact source version/date used for each analysis.
- Respect publisher terms, copyright and robots/access policies.
- Keep factual claims, attributed statements, analysis and uncertainty distinct.
- Preserve a correction history instead of silently rewriting published analysis.
