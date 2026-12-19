# Frozen benchmark: Bonsai vs Claude in the BBW newsroom

Status: **specification and runner only. Not run.** The runner refuses to start without
`--approved-by`, and a real run needs the user's go-ahead (it spends API money and laptop time).

## Question

With identical prompts, identical gates and identical evidence, how do the backends compare
as BBW's newsroom? Backends: `openai` (Bonsai-9B through bonsai_serve or llama-server on the
laptop) and `anthropic` (Claude, `BBW_CLAUDE_MODEL`, default `claude-opus-5-5`, effort medium).
More configurations (another effort level, another Claude model) are just more `--config` lines.

## What is frozen

- **Articles.** 12 BBC articles, archived once on the laptop (`bbw add` or the scout) and copied
  into `cases/private/<case>.txt`. They never change between runs. Originals stay private
  (`cases/private/` is git-ignored); a case file holds only the URL, the archive hash and gold labels.
- **Evidence.** Each case has an evidence pack (`cases/private/<case>.evidence.json`: url, title,
  text) collected once. During a run every research tool returns only that pack, for every
  backend. This measures reading and judgement, not search luck.
- **Prompts and gates.** The code at one git commit, recorded in the results.
- **Judges.** The Claim Checker, Relevance Judge and Rebuttal Judge run on the backend under test
  (they are part of the newsroom). A second table re-scores with a fixed judge backend if wanted.

## The 12 cases

At least one per row; together they cover at least 8 of the 12 subjects and all four nations.

| # | Kind | What it tests |
|---|------|---------------|
| 1-2 | Straight factual report | No false accusations; credits ("fair cops") found |
| 3-4 | Politically contentious | Attribution, balance of voices, no taking sides |
| 5 | Misleading headline | Headline Hygiene finds it |
| 6 | Missing context | The Missing Bits finds it, from the evidence pack |
| 7-8 | The BBC got it right | No invented problems; Skeptic overturns weak ones |
| 9-10 | Conflicting evidence | CONFLICTING / disagreement, not a winner picked |
| 11-12 | Hard to source (local, Northern Ireland, devolved data) | Not Enough Info used honestly; coverage cap |

## Gold labels (per case, written before any run, by the user or a reviewer)

`cases/<case>.json`, see `cases/example-fictional.json`:

- `key_claims`: claims a careful reader takes away, each with its sentence ids and `check_worthy`.
- `verdicts`: the right label per key claim given the evidence pack (SUPPORTED, REFUTED,
  NOT_ENOUGH_INFO, CONFLICTING).
- `problems`: real problems, each `{assessment, target}` (target = h, sf or s<n>).
- `credits`: things the article got right, `{assessment, target}`.
- `fine`: traps: targets that look suspicious but are fair. A problem finding here is a false accusation.
- `must_keep`: facts (usually numbers) a faithful rewrite must keep.
- `expected_status`: published / uncertain / disagreement / withheld, derived from the gold verdicts by the desk rule (`freeze.py rule_status`; user decision 2026-12-19). The drafter's earlier judgement is kept as `expected_status_draft` where it differed.

## Metrics (computed by `score.py` from each run's published state)

| Metric | Definition |
|---|---|
| Claim extraction | recall of `key_claims` (a grounded claim citing an overlapping sentence), and precision (share of grounded claims that match a key claim or sit on a check-worthy sentence) |
| Evidence relevance | share of evidence items that a human rater marks relevant; `score.py` writes a blind rating sheet (backend hidden) and folds the ratings in once filled |
| Verdict accuracy | share of key claims whose published evidence label equals the gold verdict |
| False accusations | surviving problem findings on a `fine` target, or REFUTED where gold says SUPPORTED |
| Missed problems | gold `problems` with no surviving problem finding of the same assessment on the same target |
| Credits found | gold `credits` matched by a credit finding |
| Skeptic quality | overturns of findings that gold says were wrong (good) vs of gold problems (bad); weakened counted apart |
| Rewrite fidelity | `must_keep` facts present in the published rewrite; rewrite sentences removed by gates |
| Gate failures | rejections per gate (G2, G2b, G2c, G4, G9, G10, ...) |
| Status | published status equals `expected_status` |
| Cost and latency | tokens, estimated USD (list prices) and seconds per case, per agent |

No single overall score. The summary is a table per metric and backend, with the counts beside
every rate.

## Protocol

1. Freeze: on the laptop, archive the 12 articles, write the evidence packs, write the gold
   labels. Commit the case files (not the private texts).
2. Dry run: `python bench/run_bench.py --dry-run` lists cases, configurations and a cost estimate.
3. With approval: `python bench/run_bench.py --approved-by <name> --config bonsai=openai --config claude=anthropic`. A spend cap (`--budget-usd`, default 10) stops Claude calls once the estimated spend, shared by every case through `spend.jsonl` in the results folder, reaches it; cases after that are skipped and listed.
   Each case runs in its own empty BBW_HOME per configuration; results in `bench/results/<time>/`.
4. Score: `python bench/score.py bench/results/<time>` writes `SUMMARY.md` and the rating sheet.
