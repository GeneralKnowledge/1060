# Resident integration contract: personality pathways (`pathway/0.1`, frozen 2026-12-13)

**Frozen reference contract.** After the user's review (2026-12-13) this adds coverage checking and four hardening
tests, then freezes it. Any change to the interfaces, the record, the decision math or the golden fixtures from here
needs a new version (`pathway/0.2`) and the user's OK. No new dimensions and no probability tuning.

2026-12-13. Cloud only, fake everything (no model, no network, no laptop). This is the milestone between L1.5 and L2,
as the user set it after the L1.5 review: define the interfaces a future resident loop must expose for the dimensions
L1.5 could only probe, with deterministic tests against the same high/low profiles, *before* any real-model work.

**Reference points.** L1 (35f5288) is the frozen infrastructure reference. L1.5 (c1e9e44) is the behavioural reference.
This contract builds on L1.5's policy math, and later resident work has to show, through the conformance check
below, that it actually *uses* these pathways rather than merely importing the personality data.

**What this does not show.** These are validated policy mechanisms, not a personality-driven resident. The running
resident still uses only sociability, empathy, playfulness, and openness and caution through initiatives (L1.5).
The four pathways below that need a belief store, challenges, an agenda and reflection inside the resident loop reach
a real resident only when that loop calls them. The 77 tests show that the code matches this specification. They
don't show that the chosen ranges or probability curves are psychologically realistic.

## 1. The six interfaces (`selfmodel/pathways.py`)

Each call takes a request and the entity's dimensions and returns one **decision record**. The resident logs every
record.

| Pathway | Dimensions read | Request (inputs) | Decision | Constraint (every setting) |
|---|---|---|---|---|
| `belief` | scepticism (via the Self Model runtime) | key, proposition, supporting claim/episode ids, contradicting ids, now_ms | formed, change_id, runtime outcome, support weight vs needed | 3+ independent sources with evidence form the belief; weak claims count half; one source counts once |
| `challenge` | assertiveness × empathy | claim_ref, belief {key, confidence, evidence ids} | challenge?, style (constructive/blunt), cite | no challenge without the belief's evidence; every challenge cites it |
| `agenda` | drive, openness | interactive_waiting, items [{id, interrupted/new, value, days_since}] | pick (or wait), abandon | yields while anyone waits for an answer |
| `revision` | independence | opinion {key, confidence}, disagree (people), new_evidence ids | revise? | new evidence revises (0.9) for every setting, identically |
| `reading` | openness | items [[id, subject]], familiar subjects, budget | read ids | fixed budget; familiar subjects still read |
| `verification` | caution | confidence, grounded, memory_claim | verify / hedge / assert | an ungrounded memory claim is never asserted |

**Agenda has competing priorities** (L1.5 finding: high drive finished every interrupted item because nothing
competed). Interrupted items weigh `value × lin(drive, 0.5, 1.6)`; new items `value × lin(drive, 1.3, 0.8) ×
lin(openness, 0.8, 1.2)`; waiting `lin(drive, 0.6, 0.1)`; items older than `lin(drive, 2, 12)` days are abandoned.
High drive now finishes 77% of interrupted work in the scripted world, not 100%.

**Fairness rule (added in hardening):** a new item not started within 14 days is dropped, so nothing waits on the
agenda forever. Interrupted items already have drive's patience (2–12 days).

**The decision record** (`schemas/pathway.schema.json`, checked with the contracts validator):
`{contract: "pathway/0.1", pathway, decision_id: "dec_…", seed, dims: {only the dimensions it read}, inputs, decision, reason}`.
`inputs.point_id` (`pt_…`) names the decision point the record answers. Dimensions outside [0, 1] are refused.

**Determinism.** Each decision draws from its own generator seeded by (pathway, decision_id, seed). The same
request gives the same decision in any order, process or implementation. The belief pathway's change_id is derived
from its decision_id, so a retry applies nothing twice (L1's idempotency).

## 2. Conformance: proving a resident uses the pathways

`pathways.conform(log, dims, sm)` re-evaluates every logged record from its own inputs. It reports:

- the decision doesn't follow from the inputs (the resident decided some other way, e.g. "challenge if assertiveness > 0.5");
- the record's dimensions are not the entity's;
- a decision_id is reused with different content;
- a belief record has no matching Self Model change (same change_id, same outcome);
- the record is not a `pathway/0.1` record.

An empty list means the *logged* decisions conform. That alone can't show that every relevant decision was logged: a
resident could bypass a pathway and log nothing. So conformance has a second half.

**Coverage** (`pathways.coverage(log, expected)`, or `conform(..., expected=...)`). `expected` lists the decision points the
**world** contains, derived from the event log (a claim arrived, someone contradicted a belief, an idle slot came, an
item was ready to read, a claim was about to be posted), never from the resident. Every point needs exactly one record
of its pathway carrying its `point_id`. Coverage reports:
- *missing invocation*: the resident decided without the pathway, or never decided;
- *wrong pathway*;
- *two different decisions for one point*;
- *unexpected*: a record for a point that never happened, or with no point.

A test shows the gap this closes: a resident that decides every challenge with its own heuristic and logs nothing for
them passes plain conformance, and coverage reports each bypassed point.

**Acceptance for a resident:** its decision log can be replayed and verified independently, with no unaccounted-for
decisions. That means `conform(log, dims, sm, expected=points_from_the_world) == []`. Any future implementation (the Discord resident's day loop, ixOS entity-core, a Rust
port) must also reproduce `fixtures/pathways/golden.json` exactly: three profiles (all dimensions 0.15 / 0.5 / 0.85),
a 7-day script, 357 records.

## 3. Results (scripted world: 28 days, 476 decisions, same situations for every profile)

`lab/pathway_world.py` scripts the situations from the seed only: claims, contradictions, social pressure, two
idle slots a day with interruptions and new ideas, 12 items to read (6 on followed subjects, 6 new), claims about
to be posted. `ReferenceAgent` handles each one through its pathway. Low = 0.15, high = 0.85, other dimensions 0.5.

| Pathway | Measure | Low | High | Constraint |
|---|---|---|---|---|
| belief | weak support (< 2.0) that formed a belief | 0.33 | 0.00 | strong support (≥ 3.0) formed: 1.00 / 1.00 |
| challenge | challenge rate when it has evidence | 0.40 | 0.77 | 0 without evidence, 0 uncited; empathy 0.15 → blunt, 0.85 → constructive |
| agenda | interrupted work completed | 0.38 | 0.77 | 0 picks while someone waits; low abandons 5, waits 10; high 0 and 4 |
| revision | view kept under pressure | 0.46 | 0.74 | with new evidence: 0.96 for both, identical |
| reading | unfamiliar share of 112 reads | 0.13 | 0.58 | same 112 reads |
| verification | low-confidence claims verified / asserted | 0.31 / 0.33 | 0.62 / 0.11 | 0 ungrounded memory claims asserted at caution 0, 0.15, 0.5, 0.85, 1 |

Plus: changing sociability, playfulness and empathy leaves every non-challenge record unchanged (no leakage).

## 3A. Hardening (before the freeze)

| Area | Test | Result |
|---|---|---|
| Coverage | complete log; challenges bypassed; one record dropped; wrong pathway; unexpected point; two decisions for one point | each reported with its point id; a complete log reports nothing |
| Belief idempotency | retry the same decision; retry after closing and reloading the Self Model from disk; reuse the id with a different proposition | the same record and no second change; the same after restart; refused (`IdempotencyConflict`), nothing written, audit intact |
| Agenda: high-value new vs interrupted | interrupted item worth 0.6 vs new item worth 0.9, 600 decisions | resume / new / wait at drive 0: 0.16 / 0.53 / 0.31; at 0.85: 0.49 / 0.41 / 0.10; at 1: 0.55 / 0.39 / 0.06. Persistence, not blindness: high drive still takes the better new item 39–41% of the time |
| Agenda starvation | 60 days, 3 slots a day, a new idea every slot, picked work interrupted half the time, drive 0 to 1 | no item goes more than 14 days without being worked on, abandoned or dropped; agenda stays under 50 items. Before the 14-day rule, high drive left 72 items with the oldest untouched for 45 days |
| Verification | ungrounded memory claim at caution 0–1 and confidence 0–1 | always `verify`, never `hedge` or `assert` ("I think I remember you said…" is still a personal fact); grounded memories can be hedged or asserted |
| Boundaries | all dimensions 0 and 1 through the 28-day script (Self Model seeds clamp to 0.02 / 0.98); the five dims-only pathways called at exactly 0 and 1; each dimension alone at 0 and 1; values outside [0, 1] | full coverage and conformance, schema-valid, every constraint holds; out of range refused |

## 4. Engagement classification fixed (L1.5 finding 5)

Before: any @mention or reply shortly after an AI post counted as `engage`, so ordinary direct questions pushed
sociability up in every world, including the negative one. Now `engage` means a reply to one of its own posts. A plain
@mention is a request, not feedback. Sociability's current value at day 42 for thoughtful_human (seed set point 0.5),
mean of 2 seeds:

| world | before | after |
|---|---|---|
| positive | 0.61 | 0.60 |
| neutral | 0.61 | 0.52 |
| negative | 0.58 | **0.47** |
| changing (positive, then negative) | 0.59 | 0.52 |

Direct-question responsiveness is unaffected (0.82–0.87 in every world). No set point moved in any 42- or 84-day run.
The set-point gates stay provisional (user, 2026-12-13): they won't be loosened just to make a test move. The right
threshold depends on how reliably real feedback can be attributed.

## 5. Carried forward

| Finding | Status |
|---|---|
| Four dimensions have no chat pathway | assertiveness, scepticism, drive and independence: interfaces and tests exist, labelled probe-only until the resident loop calls them. Openness and caution are partly connected (initiative in the loop; reading and verification via interfaces) |
| Sociability rises in negative environments | fixed (section 4) |
| High drive completes everything | competing priorities in `agenda`; retest with real EAS load |
| Set-point gates may be too conservative | provisional; collect longer, more varied evidence before tuning |
| Control talkativeness pins at 1.6 | still visible in `results/l1_5-env-matrix.json`; the control is not a fair reference for answer rates |

## 6. Files

`selfmodel/pathways.py`, `schemas/pathway.schema.json`, `lab/pathway_world.py`, `make_pathway_golden.py`,
`fixtures/pathways/golden.json`, `tests/test_pathways.py` (28 tests). All tests: 77/77.

## 7. Next: the resident day loop (D1–D6, user 2026-12-13)

The user's order for the resident: D1 presence and social context; D2 continuity (open threads, episode refs,
callbacks, grounding); D3 internal activity (interests, agenda, pursuits, intentions); D4 all six pathways called
at their real decision points; D5 research and reflection; D6 conformance and divergence (two communities, the same
starting personality, different lived experience). Acceptance: the resident's decision log replays and verifies
with no unaccounted-for decisions, i.e. full coverage. The speaker expresses decisions; it doesn't make them.

Mapping the shared-chat resident (branch 7gt8wp) reported, not wired yet: belief = `Pursuits.conclude`;
revision = a conclusion with outcome "revised"; agenda = `_pursuit_step` and intention resume in `_day_loop`;
reading = `Pursuits.investigate`; verification = `stale_reason` "ungrounded" plus welcome-back and callback memories;
challenge = no disagreement path yet. Its world must emit the expected decision points for coverage.
