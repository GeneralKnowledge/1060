# Human Nature & Agency

The simulation of individual character, moral behaviour, ambition, corruption and their social consequences.
It extends the one Person and the one chooser (`people.mind.decide`). It is not a second personality engine.

## Principles

These are the user's rules for this strand (2026-12-22):

1. The simulation must not assume that people are good, rational, honest, cooperative or obedient. It must
   give them the capacity to be any of those things, or their opposites.
2. Institutions describe the rules of society, not the guaranteed behaviour of the people living within it.
3. **Moral independence.** No person is assigned an overall good or evil score. Individual traits operate
   independently.
4. **Behavioural complexity.** Positive and negative traits can coexist in any individual. Contradictory
   combinations are valid.
5. **No moral determinism.** Traits influence decisions but never dictate them. Circumstances, beliefs,
   knowledge and opportunities matter.
6. Virtue is not the absence of vice, and vice is not the absence of virtue.

Tests check that outcomes are possible in both directions. They never check that the world reaches a target
rate of virtue or vice. Wrongdoing must sometimes pay, and goodness must sometimes cost.

## Milestones

| Milestone | What it adds | Gate |
| --- | --- | --- |
| 1 Personality (done) | The trait catalogue, correlated generation, named layers, the boundary, the harness and the before-picture. No live choice changes | Live choices identical to the base on 4 seeds; quadrant, correlation and heritability tests; harness and report run |
| 2 Motivated decisions (done) | Each use of `morality` and `temperament` moves to the trait it means; both are retired. New traits enter the decisions they belong to. Interaction terms tie traits to circumstances | Every trait moves some choice in the harness; no profile is deterministic; contradictory natures are not ordinary |
| 3 Rule-breaking | Intentions that outlast a decision (a borrower's plan), what is disclosed, lying about holdings, holding on to office, intimidation, believed risk of being caught | Adversarial world tests (below). New content, so it waits for the Living Atlas Phase 1 gate |
| 4 Social consequences | Reputation, retaliation, enforcement and resistance respond to behaviour. Legitimacy is kept apart from practical power | Corrupt office-holders both keep and lose power across seeds, for reasons a counterfactual can name |
| 5 Personality development | More kinds of experience move traits; a yearly cap, with bigger steps only for big shocks | One bad event moves no trait past the cap; repeated betrayal shows |

## The trait catalogue

Pack `[[personality.trait]]`. Every trait is its own axis from 0 to 1, and 0.5 is ordinary. A trait is not
one end of a slider: a person can be both honest and deceitful, or both greedy and generous.

| Group | Traits |
| --- | --- |
| Integrity | honesty, deceitfulness, sincerity, conscientiousness |
| Self-interest | greed, generosity, selfishness, ambition |
| Social | compassion, empathy, loyalty, sociability |
| Temperament | courage, caution, impulsiveness, patience |
| Power and conflict | dominance, vindictiveness, aggression, submissiveness |
| Self-regard | pride |

Six traits are stored under the older dimension names (`[[personality.dimension]]`): ambition, loyalty,
sociability (`social`), courage, vindictiveness (`vengeance`) and pride. The catalogue links them with
`legacy`. Everyone carries all 21 in `Person.persona`, plus `intellect`, which is ability rather than character.

`morality` and `temperament` are **retired** (Milestone 2). `morality` was an overall good/bad score, which the
principles rule out, and `temperament` mixed impulsiveness with aggression. Both are still drawn, so that every
other dimension keeps the value it always had, but nobody carries them. Each of their uses in the pack
was moved by hand to the trait it means:

| Was | Now, depending on the decision |
| --- | --- |
| morality in stealing, false accounts, lying, slander | honesty (down), deceitfulness (up), plus greed and caution where the risk or the gain matters |
| morality in giving, lending, forgiving, sharing land | generosity and compassion; greed against forgiving a debt |
| morality in repaying, selling to pay, working off a debt, resisting an affair | conscientiousness (and honesty) |
| morality in violence, revenge, refusing help | compassion (down), aggression |
| morality in prayer and the church | sincerity |
| temperament in challenges, quarrels, insults, brawls | aggression and impulsiveness |
| temperament in waiting, watching, holding one's tongue | patience, or impulsiveness down |

Other new uses: caution on theft and poaching, submissiveness on submitting to a new lord or withholding
dues, dominance on demanding payment and taking office, greed on demanding, seizing and buying land, empathy
on granting time, mediation and reconciliation, selfishness on going without and refusing help. Stealing food
has one interaction term, `compassion*a.young_children`: a kind person with hungry children may steal.
A successful theft moves the thief's honesty down and deceitfulness up (deception that works). The revenge goal
reads vindictiveness + aggression - compassion. Curated profiles written with a retired name translate through
`[personality.retired]`.

A trait keeps its place only if some decision reads it in a way no other trait does. Sincerity, empathy and
selfishness are the most likely to be merged, if the harness shows them redundant after Milestone 2.

## Generation

`personality.draw_traits` draws a person's new traits:

- from the person's id, in a stream of its own, so nobody's legacy values change and the same person has the
  same nature in every timeline;
- from one correlated normal model (`[personality.correlation]`). The new traits are drawn conditional on the
  legacy ones, so an ambitious person leans a little towards dominance, but never all the way. No pair is
  stronger than 0.5. Two legacy traits must stay uncorrelated, because they were drawn independently;
- leaning towards the parents' mean, with the same heritability as the legacy draw (0.4).

There are no archetypes and no assigned roles. In 10,000 drawn people, every high/low quadrant of every pair of
traits holds at least 2% (the rarest is about 3.4%), so a village of 100 meets its odd combinations.

## Layers

A person is more than their traits. `mind.layer` names the layer that each term of a decision comes from, using
the pack's `[personality.layers]` table, and the why names it too. A real example from a run: "Wulfstan the
ceorl chose to confide: trust between them (0.45) [relationship]; despite withdrawn [trait]".

| Layer | Changes over | Example |
| --- | --- | --- |
| trait | years | honesty |
| capacity | years | intrigue, stewardship |
| need | days to months | household food, debts |
| emotion | days to weeks | stress, fear, grief, shame |
| belief | weeks to years | news, rumour, reputation of others, suspicion |
| memory | years | grievance, gratitude, having been cheated |
| relationship | months to years | trust, affection, friendship |
| social | months to years | marks such as thief or reeve, standing |
| goal | a year | what the person is after now |
| habit | months | a remedy already tried for the same trouble |
| circumstance | any | everything else about the situation |

Values and norms, such as "theft is wrong", are not a layer yet. They will come with religion and cultural
memory.

## The boundary

The simulation knows each person's traits. Nobody else does. A decision may read another person only through
the decider's own memories, hearsay, reputation and relationship. `Ctx.get("t.<trait or skill>")` raises an
error, and `tests/test_traits.py` pins this.

## The harness

`python -m history_engine.people.profiles --out <dir>` runs 50 profiles from `data/fixtures/profiles.toml` through the
real `mind.decide`. The profiles are 20 named and often contradictory combinations, plus 30 generated ones.
They meet 20 of the pack's own situations under 4 circumstances (comfortable or desperate, friendly or
wronged), with 200 noise draws in each. The profiles are test fixtures and are never given to people.

It measures whether different natures choose differently, whether every nature keeps some uncertainty, whether
circumstances move choices, and which traits move any choice at all. In Milestone 1 only the 6 legacy traits
moved anything; since Milestone 2 all 21 do (`tests/test_traits.py` pins this).

## The before-picture

`python -m history_engine.people.conduct --out <dir>` reports on whole village runs, for each harmful or
rule-breaking action the pack offers:

- how often it happens;
- whether its skill check went the doer's way;
- whether anyone else answered it;
- how the doers' traits differ from everyone's.

It also lists every trait read outside `mind.decide`.

## Adversarial tests (Milestones 3 and 4)

Each passes when the outcome happens in at least one seed and is not guaranteed:

- A dishonest borrower gets the loan, defaults and keeps their land.
- An honest borrower who intends to repay loses their land after a failed harvest.
- A lender's choice is identical whether the borrower's hidden intention is honest or predatory, with the
  lender's beliefs held fixed.
- A corrupt reeve keeps power past their term, and in another seed one is removed. A counterfactual names the
  circumstance that decided it.
- A compassionate person lends when they cannot afford to, and their household suffers.
- A greedy person with plenty does not steal. A compassionate person with hungry children does.
- An undetected thief ends richer than a matched honest neighbour in some seeds.
- The same person id lives a different life in different circumstances.
