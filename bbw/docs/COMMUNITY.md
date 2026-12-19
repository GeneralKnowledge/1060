# Disputes, evidence and community reporting (design; not built)

Readers challenge a specific claim and show why. Evidence decides the outcome, not votes.
Every submission enters the existing newsroom as **untrusted input**; nothing a reader writes
is published as BBW reporting until the gates, the Skeptic and a human reviewer have passed it.

## Two kinds of contribution

| | A. Challenge an existing story | B. Start a new investigation |
|---|---|---|
| Points at | one claim or finding: `article id + revision + claim/finding id` | a question, not an article |
| Contributor gives | what is wrong (incorrect, incomplete, misleading), evidence (URL, document, exact passage), why it matters | the story, the question, what is known and uncertain, evidence, a timeline, people involved |
| Goes through | Evidence check -> Auditor -> Skeptic -> human reviewer | Research assistant (gaps, conflicts, follow-ups) -> editorial review (accuracy, fairness, privacy, legal) -> publication tier |
| Outcome | one of the outcomes below, shown beside the original finding | community investigation / independently verified report / BBW investigation |

## Dispute lifecycle

`submitted -> checking -> under review -> resolved` (or `needs clarification` back to the contributor).

1. **Submitted.** Stored privately with the contributor's account id; shown publicly only as
   "a dispute is open on this claim" (count, no content) until resolved.
2. **Checking (machine).** The evidence is fetched through the same evidence engine (registry
   hosts, robots.txt, hashes). A URL off the registry is kept as *contributor-supplied* and
   marked as such; the passage must be found verbatim in the fetched document (gate G2), and
   the Relevance Judge must agree it bears on that claim (G2c). Uploads get a hash and stay private.
3. **Auditor** proposes an outcome from the evidence; **Skeptic** argues against it (same rules
   as for findings: an overturn needs verified evidence).
4. **Human reviewer** approves, rejects, or asks for clarification. This is the one place a
   person is required, because a dispute can change what BBW says about named people.
5. **Resolved.** Public outcome and reasoning appear beside the original finding, which stays
   visible. If BBW changes its finding, a new revision is published and listed on Our own goals.

Outcomes: supported by evidence; partially supported; evidence insufficient; evidence
contradicts the original claim; disagreement is interpretative, not factual; duplicate or
irrelevant. (Tones in `design/tokens.json`, `status.dispute`.)

## Safeguards

- **No popularity contests.** Support counts may show interest; they never change an outcome.
- **Allegations stay allegations.** Every record keeps separately: what the contributor claims,
  what the evidence establishes, what BBW verified independently, what remains disputed, and
  whether the subject was given a fair chance to respond (required before a community
  investigation that names a person or organisation is published).
- **Privacy and source protection.** Contributor identity is never public unless they choose;
  personal data in uploads is redacted before anything is shown; witness details never leave
  the private store.
- **Defamation and legal check** before any community investigation is published; unverified
  submissions never appear as BBW reporting.
- **Appeals.** A contributor or a subject can appeal a resolution once; the appeal is reviewed by
  a different reviewer and logged.
- **Abuse.** Rate limits per account, duplicate detection, and the right to refuse.

## Data model (additions to the API)

- `dispute`: id, article, revision, target (claim or finding id), kind (incorrect / incomplete /
  misleading), statement, evidence[] (url | upload hash, passage, why), state, outcome,
  reasoning, reviewer decision, timestamps, revision it led to (if any).
- `submission` (new investigation): id, question, known, unknown, evidence[], timeline[],
  people[] (role, right-of-reply state), assistant notes, review notes, tier, state.
- Public JSON: `api/disputes/<id>.json` for resolved disputes; open ones only as counts on the claim.

## Build order (after the reading release)

1. Write path: a small authenticated queue service (accounts, rate limits); nothing is
   published by it.
2. Disputes on claims, end to end, with a reviewer screen.
3. The reporter workspace (guided builder, timeline, research assistant).
4. Moderation, editorial review and publication tiers; appeals.
