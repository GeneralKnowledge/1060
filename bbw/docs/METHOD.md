# BBW v0.1 method

BBW is a parody front end on a serious, auditable analysis engine. The joke is in
the branding and section names. The analysis is not a joke: every finding carries
its own evidence, and anything the engine cannot back up is dropped or marked
uncertain.

## Principles

1. **Findings, not scores.** There is no overall bias score, no `/100`, no traffic
   light. Each finding names one dimension, one exact excerpt of the original,
   what is wrong or missing, and the evidence. Readers weigh the findings.
2. **No invented sources.** An evidence item exists only if the engine fetched the
   document itself and the quoted snippet appears verbatim in what it stored
   (hash and fetch time recorded). The model may *suggest* where to look; it
   cannot cite.
3. **Allegations stay allegations.** If the original attributes a claim
   ("police said", "according to"), the rewrite keeps the attribution unless
   independent evidence establishes the fact, and then it cites that evidence.
4. **Evidence sets the weight, not symmetry.** The rewrite does not give an
   opposing view equal space by default. A claim backed by official statistics
   is reported as such; a contested claim is reported as contested.
5. **We criticise the reporting, not the people in it.** Findings are about word
   choice, omission, sourcing and structure. BBW makes no new allegations about
   anyone.
6. **History is kept, not rewritten.** The original is stored as fetched, with
   later revisions stored beside it and diffed, so corrections and headline
   changes are tracked.
7. **Gates, not a button.** BBW runs without a person approving each story (the
   person monitors the system). Automated gates decide: complete analysis is
   published; incomplete evidence is published with an uncertainty warning;
   conflicting evidence is published as a disagreement; a finding or rewrite
   sentence that fails verification is withheld and listed in the audit trail;
   a technical failure is retried and its record kept.
8. **BBW must be able to disagree with itself.** A Skeptic agent tries to
   disprove every finding; overturned findings are shown, struck through. The
   "Are we just bashing the BBC?" page counts problems, credits and overturns
   across everything published.
9. **Our own mistakes are public.** When the BBC changes a story or new
   evidence arrives, BBW re-runs and publishes a new revision. Old revisions stay
   online and every change of mind is logged on "Our own goals".

## The six assessments

| Assessment | BBW section | A finding says |
|---|---|---|
| Headline accuracy | Headline Hygiene | the headline or standfirst states more, less or other than the body supports |
| Evidence quality | The Reality Check | a factual claim is Supported, Refuted or Not Enough Info against named evidence (FEVER labels) |
| Attribution | Source Control | a claim is or is not attributed; who is quoted, how often, in what role; whose evidence is absent; whether opinion or speculation reads as fact |
| Context | The Missing Bits | background a reader needs is absent; names the evidence for it |
| Language | The Spin Cycle | a word or phrase is loaded, suggestive or presupposes a conclusion; gives a neutral alternative |
| Narrative framing | Cast List | how the story casts people and institutions (conflict, hero, villain, victim, resolution), after Frermann et al. 2023 |

Every finding has a **polarity**: `problem` or `credit`. When the evidence
backs the original reporting, BBW says so in a credit finding ("Fair Cop"), and
the rewrite keeps the original wording where nothing was wrong. A run that finds
nothing to fix is a valid result.

Each finding has a severity (`note`, `minor`, `significant`; credits are
`note`), a confidence (`low`, `medium`, `high`) and a "what remains uncertain"
line. A finding with no external evidence may stand only for assessments about
the text itself (headline vs body, language, attribution, framing), and then its
evidence is the excerpt.

**Measurements, not scores.** BBW shows counts that the method defines exactly:
claims by FEVER label, quoted voices by role, attributed vs unattributed claims,
loaded-lexicon hits. It never combines them into one number.

## Agents

| Agent | Job | Model? |
|---|---|---|
| Scout | polls the BBC UK RSS feed, de-duplicates, archives permitted pages | no |
| Monitor | re-fetches at +1h, +6h, +24h, +72h, +7d; a changed story is re-analysed | no |
| Reader | sentences, quotes, attribution, numbers, lexicon hints (code); claim typing and check-worthiness (model) | both |
| Researcher | plans searches (model); fetches allowlisted sources and stores them (code); picks verbatim snippets (model, checked by G2) | both |
| Auditor | findings on the six assessments, problems and credits | yes |
| Skeptic | argues against every finding, may search for counter-evidence, adds missed credits | yes |
| Writer | the BBW version from claims and evidence, sentence-level provenance | yes |
| Verifier | gates G3-G9 (code), then a meaning check per sentence (model) | both |
| Desk | publication status: published, uncertain, disagreement, withheld | no |
| Publisher | static site, append-only revisions, Our own goals, fairness page | no |

The workflow is a LangGraph state machine with SQLite checkpoints: a crash or a
paused model call resumes from the last finished agent.

## Pipeline (detail)

```
discover  RSS (title, summary, link, date) -> queue
fetch     robots.txt check for our user agent; store original privately
          (raw HTML, extracted text, sha256, fetched_at); re-fetch -> revisions
decompose deterministic: sentences, quotes, attributions, numbers, speakers,
          loaded-word lexicon, hedges and modals
          model: claim typing (fact / attributed claim / allegation /
          prediction / opinion / reporter framing)
evidence  model proposes questions; the engine fetches only allowlisted
          sources (Parliament, Commons Library, ONS via Nomis, Electoral
          Commission, Wikipedia for background only) and stores them
audit     model drafts findings per dimension against the claims and evidence
rewrite   model writes the BBW version; every sentence names the claim ids or
          evidence ids it comes from; a change log links each change to a
          finding
verify    mechanical gates (below); failing items are rejected, not repaired
          silently
desk      publication status from the gate results
publish   static site with the excerpt limits enforced; append-only revisions
```

## Mechanical gates (`bbw/verify.py`)

- **G1 excerpt exists:** every finding's excerpt is a verbatim substring of the
  stored original (whitespace-normalised).
- **G10 claims are grounded:** every Reader claim must cite at least one original
  sentence; its content words (at least half), numbers, names and attributed
  speaker must be found in what it cites, and a separate Claim Checker call must
  agree the sentences say it. Ungrounded claims stay in the audit trail but can
  never be used as a source for the rewrite (G7) or carry evidence.
- **G2b evidence is linked:** a snippet must name a grounded claim and share
  wording with it (or its original sentences); a finding may cite only verified
  snippets attached to its own claims.
- **G2c evidence is relevant:** a separate Relevance Judge, shown only the claim
  and the snippet, must give the same relation the Researcher gave (supports,
  refutes, context). Each evidence document records what kind of source it is
  (official statistics, legislation, parliamentary record, encyclopedia, other
  outlets' headlines) and its date where known.
- **G2 evidence exists:** every evidence snippet is verbatim in a document the
  engine fetched itself, and that document's hash matches the store.
- **G3 no new numbers:** every number in the rewrite appears in the original or
  in cited evidence.
- **G4 attribution kept:** every attributed claim, allegation, prediction or
  opinion that the rewrite restates keeps an attribution marker, unless the
  sentence cites evidence that supports that very claim. A reporter's fact we
  could not verify is credited to the original report.
- **G5 no new names:** capitalised names in the rewrite come from the original
  or cited evidence.
- **G6 no score:** the analysis contains no aggregate or numeric rating.
- **Rewrite threshold:** if more than 40% of rewrite sentences fail, the rewrite is
  sent back to the Writer once, then withheld.
- **G7 provenance:** every rewrite sentence names at least one claim or evidence
  id that exists.
- **G9 own words:** no run of 9 or more consecutive words copied from the
  original outside quotation marks (the rewrite is written from claims, not
  edited from the BBC text).
- **G8 public limits:** the public render quotes the original only in excerpts of
  at most 30 words, at most 10% of the article in total, and always links the
  original.

## The Skeptic's limits

An overturn removes a finding only if it rests on something checkable: verified,
relevance-checked counter-evidence, or (for headline, language, attribution and
framing findings) exact words from the article. A separate Rebuttal Judge, shown
only the finding and that material, must agree it shows the finding is wrong.
Anything less counts as "weakened": the finding stays, with lower confidence,
and the objection is shown.

## Coverage and indicators

If fewer than half of the check-worthy claims have usable evidence, the story is
published as "partly checked" at most. Not Enough Info is a normal outcome:
BBW's sources (Parliament, official statistics, legislation, government
publications) cannot settle every story, and a court case, a scientific study or
a conflict abroad needs evidence BBW does not yet fetch. Counts such as
loaded-word hits, quoted voices and speculative sentences are indicators about
the text, not evidence of bias, and the site says so; framing findings are
labelled as interpretations.

## Subjects and places

BBW is one UK-wide newsroom. A story has one primary subject (from twelve:
politics, economy, health, education, housing, justice, environment, science and
technology, transport, culture, sport, society), up to three secondary subjects, and
subtopics, all from `bbw/data/categories.json`. Geography is separate: UK-wide, one
or more nations, regions, and places (towns, cities, councils). The Reader proposes
the classification; the newsroom drops any subject or area not in the registry and
any place not written in the article, and logs what it dropped. Before analysis a
story carries its feed's subject and area, marked provisional on the site.

A subject page organises coverage. An investigation is BBW's deeper examination of
one or more stories; it asks a question and answers it only from analyses that
already passed the gates, and is not published while any of its stories is
unpublished.

Public audit statuses: awaiting analysis, under review, published, insufficient
evidence (published, but evidence was found for under half the check-worthy claims
or a key claim is Not Enough Info), withheld, analysis failed.

## Sources

Every source is in `bbw/data/sources.json` with its role (audited, other reporting,
evidence) and permissions: whether full text may be fetched, what is kept, what is
shown, and the conditions. The evidence engine allows exactly the hosts of
enabled evidence sources in the registry (an environment variable can only narrow
that list) and checks robots.txt on every evidence host, as it does for the BBC. The
Researcher's tools are built from the registry for the story's subject and nations:
a Scottish health story gets the Scottish Government and Public Health Scotland, a
Welsh one the Welsh Government, StatsWales and the Senedd, a Northern Irish one the
Executive departments, NISRA and the Assembly, alongside the UK-wide sources. A
source's search page is used only once `python -m bbw sources --probe` has shown it
works.

A nation or region on a story must be supported: either it comes from the feed
(BBC Scotland, for instance) or the article names it, one of its cities, its
legislature or one of its regions. Unsupported areas are dropped and logged; if
none is left, the nations the article itself names are used. Other outlets are headline and link only,
via GDELT; BBW never fetches their pages.

## Model backends

Bonsai (local) and Claude (optional) are interchangeable backends behind the same
prompts and gates; the choice is explicit, and a fallback only covers technical
failures. Every model call records backend, answering model, tokens, estimated cost
and latency in the audit trail and in `runs/usage.jsonl`.

## Fetching

robots.txt is checked before every BBC fetch. A fetch the user asked for (the
benchmark collection, a pilot run) must be allowed for BBW-research and Claude-User.
The unattended scout and monitor must also be allowed for ClaudeBot, because they run
like a crawler; while the BBC disallows ClaudeBot they fetch nothing (user decision,
19 December 2026). Evidence hosts are checked for all three.

Every redirect is checked: evidence fetches may only redirect to allowlisted
hosts, and BBC fetches only to BBC hosts that robots.txt allows us.

## Copyright and terms

- Discovery uses the BBC News RSS feeds, which publish headline, summary and
  link for this purpose. Article pages are fetched only where robots.txt allows
  our user agent, identified honestly, slowly (one request per 10 s at most).
  If robots.txt disallows us, the article text must come from the user, who
  read it, and the cloud does not try another route.
- The stored original stays private (`bbw/store/`, git-ignored). Public pages
  carry short quoted excerpts for criticism and review, with a link to the
  original, never the full article.
- This is not legal advice. Before anything goes public, the user should check
  the BBC's current terms and UK fair dealing for criticism and review.

## Identity

The name and look must not be mistaken for the BBC: no BBC logos, black block
letters, BBC red, or Reith typefaces; every page says "independent parody
watchdog, not affiliated with the BBC". "British Broadcasting ..." is a
confusion risk because it copies the start of the BBC's legal name; the working
code name is `bbw`, and the display name is a setting.
