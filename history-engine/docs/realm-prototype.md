# Realm prototype: one person, holdings, institutions, orders

Package `history_engine/realm/`, built on the Regional Society Test R1 (`history_engine/region/`, PR 71).
It is the early small prototype asked for in section 7 of the World Completeness Framework review: a
generated hundred (two villages and a market place) where a beggar, a cottager, a reeve and a lord are the
same kind of person and differ only in what they hold, can reach, believe and can make others do.

## What it is built on (no parallel world state)

| Package | Owns |
|---|---|
| `region/` | places, households, the shared `settlements.Economy`, the weekly six-phase clock, the ledger, the invariant audit |
| `people/` | the `Person` schema (`village.Person`) and choosing (`mind.decide`), used unchanged |
| `realm/` | assets, entities, offices, rights, delegations, orders, the requirement grammar, the decision adapter |

* **The clock is the regional prototype clock**, not the engine's authoritative clock. The realm's month runs
  in the `decisions` phase of the last week of each month. Joining the engine to one clock and one economy is
  milestone 4, which is out of scope here.
* Grain lives in one place, the Economy's household `store_kg` or a settlement's `lord_store_kg`. Every movement
  goes through `Economy.apply` (`transfer`, `lend`, `repay`, `forgive`, `seize_land`, `migrate`, `death`,
  `work_done`) or is recorded as a ledger event. The region's conservation and causes audit runs every phase.
* `mind.decide` is called through an adapter (`Realm.decide`). It is never modified or copied. The adapter
  finds options from requirements, records what could not be chosen and why, calls `mind.decide`, and writes a
  `decision` record with the options offered, the could-not list, a snapshot of holdings and the chosen
  action's requirements.

## The data model

* **Asset**: owner, possessor, custodian (office), controller (office), tenure. The quantity is always read
  from the Economy inventory. A tenant's land is owned by the manor and possessed by the household. The manor's
  store is in the custody of the reeve's office and controlled by the lord's office.
* **Land is held in parcels.** Each parcel is an asset with acres, inventory, owner, possessor, custodian,
  controller and tenure. A household's or settlement's acreage in the Economy is the sum of the parcels it
  possesses. Every transfer goes through `move_land`, which splits a parcel when only part moves and keeps
  the Economy and the parcels in step: grant, sale (only land the seller owns), eviction (only land held of
  the evicting entity), loss, a household leaving (the Economy has already moved the acreage), and escheat
  (no heir: land held of an entity goes back to it; a freehold goes to the lord of the place, else the
  common). Inheritance changes the owner of the grain, goods and freehold parcels. `Realm.reconcile()` runs
  in the records phase every month and adds an `assets` violation when the two disagree.
* **Office**: separate from its holder. It keeps its rights and delegations when the holder dies, leaves or is
  dismissed, and is refilled: the lord's choice for reeve, the members' choice for elder and hundredman, the
  heir for the lordship.
* **Right**: claimed by an entity (a `right_claimed` record), exercised by an office, of a type (taxation,
  economic, land, legal), over a group, by custom, claim or contract. Debts are private rights held by a
  person.
* **Recognition** is each person's own belief (`beliefs["right:<id>"]`, confidence 0–1), seeded from loyalty
  and membership, and moved by experience: complying, being seized from, court rulings, a refusal that goes
  unpunished. Nobody recognises anything universally.
* **Delegation**: right, from-office, to-office, scope, since, until, revoke-if. The render and labour rights
  are delegated from the lord's office to the reeve's office, so a new reeve inherits them.
* **Order**: issuer, receiver, right, delegation used, what, quantity. Both sides decide:
  * the receiver can comply, pay part, offer goods instead, delay, conceal, refuse, appeal to the court
    (only against a claim they don't accept), or flee;
  * the issuer, after a refusal, can enforce, refer it up to the lord, take it to court, evict, remit it, or
    let it be.
* **Entities**: the manor (lord, reeve), the hundred court (hundredman) and one community per village (elder).
  The market is a place with no entity. Membership is read off holdings, never off a class label:
  * manor: holds land owned by the manor;
  * community: holds land in the village;
  * court: heads a household with land or substantial goods.

## Requirements: options come from holdings

Each action declares `requires`. A failed requirement gives a machine-readable code (`missing:<requirement>`)
and words. The grammar:

* `own:`, `use:` and `control:` with quantities
* `right:`, `righttype:`, `claimable:`
* `member:`, `access:market`, `access:court`, `recognise:<entity>.<right>`
* `able`, `delegated`, `followers>=N`, `able_to_pay`, `can_substitute`, `order_is_new_right`, `office`
* `cond:<expression>`, `other:<role>` (someone to turn to)

Occupation is read nowhere.

## Results (`python -m history_engine.realm.experiments`, generated hundred, years 2–3 harvest failure)

### Acceptance 1: the same person (6 seeds; the first beggar; every branch starts from the identical world)

| Case | Distinct options | Opportunities | Orders received | Orders issued | Hunger months | Alive at end |
|---|---|---|---|---|---|---|
| A landless | 10.2 | 52.8 | 7.8 (debts) | 0 | 22.0 | 1/6 |
| B inherits a 15-acre manor plot with a team share | 15.3 | 39.7 | 18.5 | 0.2 | 6.0 | 6/6 |
| C comes by a 1,200 kg grain store | 17.0 | 48.7 | 6.2 | 2.7 | 14.5 | 2/6 |
| D appointed reeve | 16.3 | 50.8 | 2.5 | 62.5 | 16.0 | 2/6 |
| E plot, lost in year 4 | 15.3 | 64.7 | 14.0 | 0.2 | 15.7 | 5/6 |
| F plot, lost in year 3, regained in year 5 | 16.3 | 46.0 | 15.2 | 0 | 11.2 | 6/6 |

What each holding changes:

* **The plot (B)** binds the holder to the manor's render and labour: orders received go from 7.8 to 18.5.
  It also makes them a member of the manor, community and court.
* **The grain store (C)** opens grain choices: sell, lend, hoard, give alms, refuse a beggar, seize back
  after a theft. It opens no office choices.
* **The reeve's office (D)** opens the office's choices: report true or less, refer a refusal up, remit,
  hold to custom, wait and see. But office alone does not feed the reeve: D dies as often as C.
* **Losing the plot (E)** puts the reason in the could-not list (`sell_land: owns no land`, `petition_lord:
  not a member of any manor`) and adds hunger.

Every run carries chains with ledger ids: holding snapshot → requires → decision id → world change → later
records that cite it (`chains` in the results).

### Acceptance 2: competing rights over the same grain (6 seeds, 47 manor households)

In October the manor's render, the community's collection and the court's fine each demand 40% of the
household's grain. Who asks first rotates between households.

* All 141 claims are ledger records.
* No household paid more than it had, and grain paid equals grain received by the claimants.
* The outcomes are spread: render complied 19, part 15, refused 4, concealed 1, goods instead 3, remitted 2,
  let be 3; similar spreads for the collection and the fine.
* The third claim gets about half of what it asks for (0.51 against 0.64 for the first): later claims meet
  emptier barns and harder choices.

### Identical holdings, different beliefs (10 seeds, 90 pairs)

The same render order goes to the same tenant from the same state, once believing the lord's right (0.85) and
once doubting it (0.15). In 20 of 90 pairs (22%) the decision differs. It is almost always comply → appeal to
the court, because the court appeal is open only against a claim the person does not accept.

### Removing a holding

At month 20, for each kind of holding removed, every option lost names the missing requirement:

| Removed | Options lost | Named | People losing options |
|---|---|---|---|
| grain | 73 | 73 | 19 |
| goods | 8 | 8 | 8 |
| land | 68 | 68 | 39 |
| office | 11 | 11 | 4 |

### Entities present or absent (10 seeds, paired; land, people and grain kept)

Each cell is the mean change from the full world, with seeds up/down in brackets.

| Without | Orders | Relief kg | Hunger months, poorest | Thefts | Seized kg | Evictions | True convictions | False convictions |
|---|---|---|---|---|---|---|---|---|
| manor | −128 (0/10) | −1,603 (0/10) | +43 (7/3) | +5.2 (6/3) | −195 | −0.6 | −0.7 | +0.3 |
| court | −8 | +86 | −0.7 | −0.2 | +363 (6/1) | +0.8 (6/0) | −1.7 (0/8) | −0.2 |
| community | −12 | +261 | −16 (2/8) | +4.8 (9/1) | +19 | +0.6 (6/0) | 0 | +1.0 (8/0) |

Without a community, thefts and false convictions rise and grain becomes more unequal (Gini +0.03, 9/1).

### Delegation failure (10 seeds; the appointed reeve's traits set at the start)

| Reeve | Skimmed kg | Render compliance | Seized kg | Dismissed |
|---|---|---|---|---|
| loyal and able | 0 | 0.65 | 481 | 0 |
| disloyal | 766 | 0.65 | 269 | 0.1 |
| incompetent | 369 | 0.63 | 411 | 0.1 |
| distrusted by the lord | 369 | 0.65 | 424 | 0.1 |
| delegated right not recognised | 302 | 0.55 | 380 | 0.1 |

### Decision opportunities by position (6 seeds, described by holdings at the start)

| Position | People | Opportunities | Kinds of situation | Distinct options | Orders issued |
|---|---|---|---|---|---|
| lord | 6 | 46.5 | 6.5 | 18.2 | 5.7 |
| reeve | 6 | 46.7 | 6.3 | 25.8 | 105.5 |
| elder + hundredman | 6 | 53.7 | 5.7 | 21.8 | 8.8 |
| middling holder | 166 | 14.9 | 1.8 | 9.0 | 1.8 |
| landless, alone | 12 | 52.8 | 1.8 | 9.6 | 0 |
| household members who aren't the head | 20 | 0 | 0 | 0 | 0 |

The lord now has more kinds of situation than any commoner (the featurecheck WARN `power_widens_choice` was
lord 22 vs median commoner 32 in the village). A landless person has as many opportunities, but nearly all of
them are hunger.

## Status levels

| Capability | Available | Runnable | Causal | Emergent | Counterfactually verified |
|---|---|---|---|---|---|
| Options from holdings, could-not with codes | yes | yes | yes | – | yes (forced removal) |
| Same person, different holdings | yes | yes | yes | – | yes (paired ladder) |
| Orders decided on both sides | yes | yes | yes | yes (refusal → refer up → eviction chains) | partly (belief pairs) |
| Competing claims on one inventory | yes | yes | yes | yes (position effect) | no (rotation only) |
| Recognition as individual belief | yes | yes | yes | yes (spread grows from rulings, seizures) | yes (belief pairs) |
| Delegation through office, dismissal | yes | yes | yes | rare (0.1 dismissals per run) | yes (reeve variants) |
| Manor / court / community | yes | yes | yes | – | yes (entity counterfactuals) |
| Claiming a new right (requisition) | yes | yes in dearth | yes | yes | no |

## Gaps found

Review decision (2026-12-20 19:43Z): these stay documented as **model assumptions**. The economy is not
claimed to be socially generated. Individual agency for dependants is an explicit later milestone, starting
with a few independent decisions and testing their consequences.

1. **Only household heads decide.** Wives, grown children and retainers (20 people over 6 seeds) faced no
   decision at all. Hunger, orders and surplus come to the head. Next: situations for dependants (work
   elsewhere, leave, marry out, steal).
2. **The Economy's rule flows still decide on their own** (`settlements.py`, not edited here):
   * every household sells 300 kg a year for cash needs, even a beggar on their own. This is why C's grain
     drains in two years;
   * surplus over 1.5 years' food turns into goods that wear by 35% a year;
   * bordars and cottars are paid fixed wages from the lord's store;
   * a lord's income is sent only if `holder` is set (left unset here, so the manor store just grows to about
     19 t over 8 years, because no lord spending is modelled).
3. **Trade beyond the hundred is not simulated.** The trading household gets a fixed 1,600 kg a year in goods,
   recorded as `trade_income` with `model_gap: true`. Grain bought from outside costs 1.6× and is recorded as
   `grain_imported`.
4. **Skimming ignores competence and the lord's trust.** The "incompetent" and "distrusted" reeves skim the
   same 369 kg in every seed, so neither trait enters the reeve's report decision yet. Only loyalty does.
5. **Dismissal is rare.** The lord dismisses only on heard skimming, and that is seldom seen.
6. **Office without income.** A beggar made reeve gets no allowance or rent remission, and dies as often as
   one with a grain store.

## Running it

```bash
python -m pytest tests/test_realm.py               # 18 tests, about 20 s
python -m history_engine.realm.experiments --out build/realm     # all experiments, about 90 s
```

---

# Regional Protection and Authority Emergence

Pack `realm/data/region.toml` (extends the hundred pack), module `realm/protection.py`, experiments
`experiments.protection_experiments`, tests `tests/test_protection.py`. Built on the same Region, Economy,
ledger and regional prototype clock. That clock is still not the engine's authoritative clock.

## The world

* **Settlements:** a manor village, a free village, a poor woodland hamlet and a market place. Each village
  has one road to the market: 0.2, 0.5 and 0.9 "wild". Run length is 10 years, and the second harvest fails.
  All of it is generated.
* **Outlaws (MODEL ASSUMPTION).** Outlaws from beyond the hundred are not simulated people. They are a
  monthly raid chance per village (exposure 0.3 to 1.0, higher after a failed harvest) and a chance of
  meeting robbers on a road. Each raid and robbery is a ledger event with a config cause. Whether a raid
  succeeds depends on who guards the household.
* **People of the hundred also cause insecurity.** Hungry, able people may choose `waylay` and rob
  travellers on their road. A victim may recognise them.
* **What insecurity does:**
  * a raid drives off an ox or takes grain (the Economy's livestock and store);
  * a robbery takes the goods carried, and nothing is bought;
  * fear of a place or road is a per-person belief. It comes from seeing or suffering a raid, or from
    gossip (weakened by trust), and fades monthly;
  * fear of the road makes people skip the market (`market_avoided`).

## Protection: decisions, not a character class

**`insecure`** (anyone adult who feels unsafe; looked at every 3 months). The options are:
* organise a watch;
* join one;
* contribute grain to one (heads of household);
* fund one from the community chest (whoever holds the elder's relieve right);
* keep to ourselves.

Organising is harder where someone already keeps watch, but it is never forbidden, so protectors can
compete.

**`protecting`** (each protector, every 3 months). The options are:
* keep the guard;
* ask households for help (each decides);
* guard everyone;
* claim a due;
* demand it;
* squeeze;
* stand down.

**Followers** are fed by the protector, from the fellowship's chest if there is one, or they may drift
away.

**Protection is not authority.** A watch gives no right over anyone:
* `claim_protection_due` needs 2 followers and 3 households helped. It forms a fellowship (office: captain,
  chest: its own inventory) and claims a right.
* Each person's recognition of that right starts from their own experience of the watch: trust, gratitude,
  whether they were protected.
* Demanding the due is an ordinary order. The household can comply, pay part, conceal, refuse, appeal to the
  court or flee. The captain can enforce (needs followers), go to court, or let it be.
* Squeezing demands from every household, protected or not.

**Death.** A watch that is only one person's arrangement ends with them. A fellowship's captaincy passes to a
follower or client, chosen by standing, martial skill and trust. Followers stay or go by loyalty.

## Experiments (10 seeds, paired; `python -m history_engine.realm.experiments`)

| Branch | Hunger deaths | Oxen stolen | Robberies | Raids driven off | Market trips skipped | Protectors | Due claimed | Paid freely kg | Paid on demand kg |
|---|---|---|---|---|---|---|---|---|---|
| natural | 13.4 | 16.1 | 8.3 | 27.6 | 7.4 | 4.6 | 0.5 | 5,186 | 13 |
| no protector possible | 32.9 | 31.8 | 18.2 | 0 | 14.2 | 0 | 0 | 0 | 0 |
| at most one protector | 25.5 | 26.4 | 16.1 | 10.7 | 12.1 | 1 | 0.1 | 1,808 | 0 |
| voluntary only (no due) | 13.4 | 15.9 | 8.4 | 27.6 | 7.6 | 4.7 | 0 | 5,236 | 0 |
| no community | 16.2 | 16.6 | 10.4 | 25.9 | 4.9 | 4.8 | 0.4 | 5,139 | 4 |
| key protector dies a year in | 17.1 | 17.8 | 9.5 | 23.8 | 8.2 | 5.6 | 0.2 | 4,930 | 3 |
| key protector never acts | 16.8 | 17.1 | 8.4 | 24.1 | 7.2 | 4.5 | 0.1 | 4,958 | 0 |
| key protector exploitative | 13.9 | 15.8 | 8.1 | 28.3 | 6.8 | 4.6 | 0.8 | 5,117 | 416 |

Seeds up/down are paired against the natural run:

* **No protector possible:** deaths up 10/0, oxen stolen up 10/0, robberies up 10/0.
* **At most one protector:** deaths up 9/1. Competition between protectors protects more people.
* **Voluntary only:** the same as natural. Dues are claimed in only half the seeds, and demanded even less.
  Protection here runs almost wholly on free help.
* **No community:** robberies up 8/2, deaths up 6/3. Fewer market trips are skipped (down 8/2), because
  without the community's chest people turn to the road more.
* **Key protector dies or never acts:** deaths up (8/1 and 7/3). Someone else usually steps in, but later and
  weaker (raids driven off down 6/1 and 6/2). The individual mattered, and wasn't irreplaceable.

## Who is protected, who pays, who is left out (natural, 10 seeds, by description at the start)

| Position | Households | Share of months covered (with a protector near) | Paid per household kg | Left out | Raids suffered per household |
|---|---|---|---|---|---|
| middling holder | 165 | 0.95 | 227 | 3 | 0.74 |
| large holder | 18 | 0.95 | 248 | 0 | 0.44 |
| smallholder | 18 | 0.90 | 102 | 0 | 0.78 |
| landless, alone | 30 | 0.43 | 15 | 8 | 0.03 |
| lord | 10 | 0.56 | 3 | 0 | 0.10 |
| trader | 10 | 1.00 | 56 | 0 | 5.3 |

* **Landless people are the excluded:** covered under half the time, and 8 of 30 were never covered though a
  protector was near. Raiders rarely bother them (nothing to take).
* **The lord pays almost nothing** and relies on his own retainers.
* **Dependency:** in 7 of 10 seeds every covered household depended on a single protector. In the rest,
  70–88% did.

## Fellowships, exploitation and survival

* **Different histories from one world.** In 10 seeds the key protection had 7 distinct (origin, village,
  kind) signatures:
  * 4 became fellowships claiming a due, and 6 stayed voluntary watches;
  * founders were middling holders (7), an elder, a smallholder and a landless man;
  * the hamlet produced the key protector in 7 seeds.
* **Recognition of a claimed due** ranged 0.39–0.79 in natural runs. It is never automatic.
* **Survival.** The founder of a fellowship was killed a year after the claim in 8 runs:
  * in 7, the captaincy passed on and the fellowship continued;
  * in 1 (hamlet, exploitative branch), seven successive captains died or failed and it ended with no one
    to lead it.

  A personal watch always ended with its founder (10/10).
* **Exploitative founder** (the same person with morality 0.05, ambition 0.95):
  * squeezes in 5 seeds. Recognition of the due falls below 0.4 in 4 of those (0.19–0.36), and is 0.57 in the fifth;
  * households comply, pay part, conceal and appeal. The court struck 11 demands and upheld 5. Enforced
    seizures took 85 kg on average;
  * the exploitative protector is not removed: nobody organises against a protector yet (see gaps).

## Gaps (Protection milestone)

1. **No resistance against a protector.** People can refuse, appeal and leave one-to-one, but there is no
   collective action: no rival protector organised *against* a tyrant, and no hue against a captain.
2. **Protectors don't move.** A protector guards only their own village. Escorts along roads exist only for
   clients travelling from it, and no one guards a road as such.
3. **Merchants don't choose routes.** The trader's income is still the flagged model gap. Merchants avoiding
   roads is seen only as household trips skipped.
4. **Oxen are never replaced** (Economy rule). Raids therefore have a long tail that makes protection look
   more valuable than it would be with an ox market.
5. **Only heads decide** about household grain. Dependants can now join a watch, the first independent
   dependant decision, but nothing else.

# Protector, tyrant and community (review of 2026-12-20, 20:04Z)

The asset fix and the protector results above are **frozen baselines**: `tests/data/realm_baseline.json` holds the
digests of the hundred runs and the regional runs (seeds 1-3) at 8b77e93, and `test_frozen_baselines_unchanged`
fails if any later mechanism changes a single record. (One fix was needed to make them meaningful: the "why not"
text in `people/mind.py` iterated a set, so the digests depended on `PYTHONHASHSEED`. Behaviour never did. The line
is now sorted, the same one-line fix the village branch already has.)

Everything new is in `region_resist.toml` (extends `region.toml`, same world id so the same seed gives the same
people) and `realm/resistance.py`. With collective action switched off and no style set, that pack reproduces the
frozen runs event for event (`test_resistance_off_reproduces_frozen_region_runs`).

## Collective resistance, made hard on purpose

A household joins collective action only through these steps, each a decision or a piece of knowledge it has:

1. **Feels oppressed**: a fellowship demanded from it in the last year, weighted by how little it recognises the
   due and whether grain was seized (`a.oppression`).
2. **Learns others feel the same**: grievances pass only by gossip between people who talk and trust each
   other (trust ≥ 0.35, same village) (`a.shared_grievance`).
3. **Calls a meeting or joins one**: courage, sociability, grievance and fear of the captain decide; joining
   needs trust in whoever called it.
4. **The organiser decides what the league does** every quarter: hide grain together, take the demands to the
   hundred court, petition the lord, back a rival protector (or raise one from the league), take up arms, leave
   together, wait, or disband. Members who stand with a league are more willing to refuse or conceal a demand.
5. **The captain may hear of it**: any member who still trusts the captain may let it slip. The captain then
   decides to break the league (takes a share of the organiser's grain; members remember fear and grievance and
   the less brave quit), concede (no demands for a year), or ignore it. An armed rising is a contest of
   strength (members' martial skill vs the fellowship's power) with real losses on both sides.

If the organiser dies or leaves, the boldest remaining member takes the league on, or it ends.

## Conditions (10 seeds, paired, `tyrant_experiments`)

Styles are experimental conditions on the protector's nature (whoever organises a watch gets it; a successor keeps
their own nature): **voluntary** protects and asks nothing; **reciprocal** is ambitious but fair and asks a due sized
by raids driven off since the last demand; **exploitative** claims early and squeezes. "Off" = households can only
answer one by one.

| condition | hunger deaths | left | raids repelled | households protected | given freely kg | paid under demand kg | taken to punish leagues kg | demands | not paid willingly | struck by court | leagues | wealth end/start |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| natural | 13.4 | 8.2 | 27.6 | 26.5 | 5186 | 13 | 6 | 0.9 | 0.4 | 0.1 | 0.1 | 1.50 |
| voluntary | 13.8 | 7.1 | 27.0 | 26.5 | 4863 | 0 | 0 | 0 | 0 | 0 | 0 | 1.49 |
| reciprocal | 12.9 | 8.3 | 28.3 | 26.6 | 5286 | 67 | 44 | 7.1 | 2.8 | 1.1 | 0.9 | 1.51 |
| reciprocal, off | 12.9 | 7.9 | 28.3 | 26.6 | 5295 | 69 | 0 | 7.3 | 2.9 | 1.1 | 0 | 1.53 |
| exploitative | 15.1 | 10.0 | 28.5 | 26.0 | 4512 | 2112 | 2123 | 56.7 | 21.9 | 7.5 | 13.7 | 1.36 |
| exploitative, off | 14.2 | 8.0 | 28.2 | 25.9 | 4728 | 2186 | 0 | 55.3 | 20.3 | 7.4 | 0 | 1.51 |
| one protector in the region | 25.5 | 6.8 | 10.7 | 8.1 | 1808 | 0 | 0 | 0 | 0 | 0 | 0 | 1.05 |
| one per village | 13.8 | 8.0 | 27.4 | 26.5 | 5163 | 11 | 0 | 0.6 | 0.2 | 0.1 | 0 | 1.48 |
| exploitative, one per village | 15.6 | 10.2 | 28.5 | 26.1 | 4542 | 1759 | 1810 | 50.1 | 18.6 | 6.7 | 13.1 | 1.36 |
| ox market | 12.2 | 8.2 | 29.2 | 26.4 | 5373 | 3 | 6 | 0.6 | 0.4 | 0.1 | 0.1 | 1.80 |
| wealth draws raiders | 14.1 | 7.0 | 34.9 | 26.7 | 5753 | 13 | 0 | 0.9 | 0.4 | 0.1 | 0.1 | 1.44 |

Excluded households (near a protector for 6+ months, never covered) stay at about 1-1.6 per run in every condition:
the landless.

### Does collective resistance succeed, fail or make things worse?

Mostly worse, as modelled. Against an exploitative protector, 137 leagues formed over 10 runs. Outcomes: 68 broken by
the captain, 29 disbanded, 12 nobody joined, 9 left the hundred together, 4 captain conceded, 1 drove the captain
out, 1 rising crushed, 9 still standing at the end. Leagues mostly hid grain together (72) or backed a rival (47);
they went to court 19 times. Paired against resistance off: households lost **1,832 kg more** in 8 of 10 seeds,
because breaking leagues cost them 2,123 kg while it saved only 75 kg of demanded grain. 2 more households left per
run, and hunger deaths rose by 0.9 (5 seeds up, 3 down).

Sensitivity to the one invented number in that cost (`break_take`, the share of the organiser's grain taken when a
league is broken, 0.5): at 0.2 the loss is still +1,167 kg (8/10). At 0 (only fear and grievance) households still
pay **more** under demand (+444 kg, 9/10), because league members refuse more and refusals get enforced, but hunger
deaths fall by 1.0 (4 down, 1 up) and courts strike more demands (+1.4). So the direction (individual defiance
backed by a league provokes enforcement) does not hang on that number; the size of the loss does.

Collective action is clearly difficult: captains heard of 119 of 137 leagues, because members who still trust the
captain talk. Whether it is *too* difficult is a calibration question, not a finding.

### Coverage or competition?

The two explanations separate cleanly. **One protector per village** (capacity kept, no rival inside a village) is the
same as natural: +0.4 deaths, 2 seeds up and 0 down. **One protector in the whole region** is far worse: +11.7 deaths
against one-per-village, 9 of 10 seeds. Rivals inside one village were rare in the natural runs anyway. So the earlier
"several protectors beat one" result is **coverage and capacity, not competition**.

Under exploitation, removing rivals did not make things worse here: exploitative with one per village took 636 kg
less (0 seeds up, 7 down) and had slightly more deaths (+0.5). Competition as a check on exploitation is not shown.
Rival protectors do get used as a way out (leagues backed a rival 47 times), but backing a rival did not cut what
was paid.

### Reciprocal vs voluntary

Reciprocal protectors claimed a due in 7 of 10 seeds, made 7 demands per run and took 67 kg; 2.8 demands per run were
not paid willingly and the court struck 1.1. Against voluntary: 534 kg more passed to protectors (10/10), and hunger
deaths were 0.9 lower (3 up, 5 down). A due sized to service was mostly accepted, and leagues against it were rare
(0.9 per run; 2 of 9 ended with the captain conceding).

### Protection and dependency (wealth draws raiders)

With raids drawn by a village's growth in wealth (`wealth_draws`, a model assumption): raids repelled rose in 10 of
10 seeds (+7.3), oxen stolen in 8 of 10, and households gave 562 kg more to protectors (9/10). Wealth ended lower in
8 of 10 seeds. That is the start of the loop the review described: prosperity draws raiders and households give more
to protectors. It did **not** turn into accepted demands within 10 years. The share of demands paid did not rise from
the first half of a run to the second: it rose in 4 of 10 exploitative runs and 1 of 5 reciprocal ones.

### Ox recovery (separate switch)

With an ox market (a household that lost oxen may buy one for 250 goods): wealth ended higher in 10 of 10 seeds
(1.8 vs 1.5) and hunger deaths fell by 1.2 (5 down, 2 up). Protection results (raids repelled, households covered)
barely moved. Permanent ox loss therefore overstated the value of protection somewhat, but not the ranking of
conditions.

### Succession: what does a successor inherit?

The founder of the first fellowship to claim a due is made to die a year after the claim.

| | runs | fellowship outlived founder | clients' trust in old → new captain | recognised the due | followers before → after | chest kg |
|---|---|---|---|---|---|---|
| reciprocal | 7 | 7 | 0.79 → 0.47 | 0.64 | 2.3 → 1.6 | 6 |
| exploitative | 10 | 7 | 0.64 → 0.46 | 0.35 | 5.8 → 3.4 | 151 |

The position, the chest and the claimed right pass on whole. Personal loyalty does not: clients' trust drops to
the successor's own standing, and about a third of followers walk away. Recognition of the due is what it was, so an
exploitative fellowship's successor inherits a due most households do not accept. Of the 3 exploitative fellowships
that did not survive, 1 successor was driven out by the households, and 2 found no one left to lead. No orders were
open at any succession, so obligations in flight were not tested.

## Bugs found and fixed

- **Succession inside a dying household.** When a captain's whole household starved, the captaincy passed to the
  next member of the same household. The new head counts as a client by inheritance. That made chains of four
  "successions" in one month. The successor now never comes from the dead captain's household. Frozen baselines and
  the earlier protector results are unchanged.
- **League with no organiser.** A captain could try to punish an organiser whose household had gone (this crashed
  at `break_take` 0.2). The boldest remaining member now takes the league on, or it ends.
- **Name collision.** The league's petitions first shared action names with the hungry household's
  `petition_lord`/`petition_court` and silently replaced them. They are now `league_to_lord`/`league_to_court`.

## Gaps (this milestone)

- Collective resistance is mostly self-defeating as modelled. The informer rule (any member who trusts the captain
  may tell) and the cost of being broken are model assumptions; secrecy, oaths among members and choosing whom to
  invite are not modelled.
- Competition as a check on exploitation is not shown. Households can back a rival, but rivals do not compete on
  price or terms.
- No road protection yet (unchanged from the last milestone).
- Dependency: the wealth-draw loop raises giving but not acceptance of demands within 10 years. Longer runs are needed.
- Obligations at succession (open orders) were never present at the moment of death.

# Collective action: information, coordination and retaliation (review of 2026-12-20, 20:53Z)

`collective_action_experiments` (10 seeds, an exploitative protector in every arm). Each arm is compared with the
paired run where households can only answer one by one ("off"), and with arm A. Each arm changes one identifiable
circumstance; no arm gives leagues a strength bonus.

| arm | what changes |
|---|---|
| A-frozen | the resistance of commit 0a08e38, unchanged |
| A | corrected information model (`honest_leaks`): the organiser never betrays their own league; the captain hears only from a member, or from someone who was asked to join and declined |
| B private | the captain cannot hear of a league from anyone |
| C delayed | nobody can let it slip in a league's first 6 months |
| D weak enforcement | the captain's seizures and the grain taken to break a league succeed only by half |
| E outside support | any league can take its case to the hundred court (no court membership needed), and a ruling against the due shields every member for a year |
| F vetting | an organiser takes in only people who trust them more than they trust the captain |

## First: the frozen result was partly an artefact

Every league now has a dossier: who proposed it, who joined and when, who was asked and declined (and what they did
instead), who told the captain and how they knew, what the captain did, how members answered demands while they were
members, how it ended, and members' household wealth against the same households in the paired run.

The dossiers change the reading of "captains heard of 119 of 137 leagues":
- **In 100 of those 119, the "informer" was the organiser.** The frozen rule let any member let it slip, and the
  person who called the meeting was a member.
- **99 of 137 leagues never got a second member.** In 81 of the leagues the captain heard about, nobody but the
  organiser had joined.

So most frozen "leagues" were one person calling a meeting nobody came to, followed by that person betraying it.
The frozen arm is kept so this stays reproducible. Arms A to F use the corrected rule.

## Results (10 seeds; means per run, paired against "off")

| arm | leagues | nobody joined | captain heard | heard after (months) | informer was | broken by captain | grain taken to punish (kg) | transferred vs off (kg) | hunger deaths vs off | left vs off | members' households better off than without a league |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A-frozen | 137 | 99 | 119 | 0.8 | organiser 100, member 19 | 68 | 2,123 | +1,832 (8/10) | +0.9 | +2.0 | 42 of 137 |
| A | 128 | 84 | 96 | 1.1 | asked and declined 78, member 18 | 50 | 1,835 | +1,800 (9/10) | +1.8 | +2.1 | 43 of 128 |
| B private | 134 | 85 | 0 | - | - | 0 | 96 | +78 (6/10) | +0.6 | +4.2 | 50 of 134 |
| C delayed | 131 | 86 | 59 | 6.1 | declined 51, member 8 | 29 | 1,314 | +1,403 (9/10) | +1.2 | +3.3 | 38 of 131 |
| D weak enforcement | 132 | 90 | 103 | 0.9 | declined 87, member 16 | 54 | 1,065 | +943 (9/10) | -0.1 | +2.7 | 53 of 132 |
| E outside support | 137 | 92 | 103 | 1.1 | declined 86, member 17 | 52 | 1,816 | +1,771 (9/10) | +1.1 | +2.4 | 45 of 137 |
| F vetting | 179 | 164 | 63 | 2.9 | declined 55, member 8 | 39 | 1,203 | +1,022 (7/10) | +1.7 | +0.6 | 60 of 179 |

Against A, per seed:
- **B private** cut the grain transferred by 1,722 kg (8 of 10 seeds down).
- **D weak enforcement** cut it by 857 kg (9 of 10), with 1.9 fewer hunger deaths (6 down).
- **F vetting** cut it by 777 kg (7 of 10).
- **C delayed** cut it by 396 kg (6 of 10).
- **E outside support** changed almost nothing (-29 kg).

## What it shows

1. **Information explains the cost of resisting, not the failure to win.** With no leaks at all (B), the punishment
   almost disappears: 96 kg taken against 1,835 in A. But households were still not better off than without leagues.
   They paid 257 kg more under demand (7 of 10 seeds), refused 3.1 more demands that were then enforced, and 4.2 more
   households per run left. No captain conceded in any private run, and only 1 was driven out. Hiding the league
   removed retaliation, but left the league with nothing that could make the captain change course.
2. **The bottleneck is coordination: getting a second member.** In every arm, two thirds of leagues never got past
   the organiser. Asked to join, most people chose to "bear it": 976 such choices in A, by people who had heard of
   the league from someone they trusted. Members kept one at a time; nobody recruited.
3. **With the corrected model, the captain hears from people who were asked and said no.** This is a real channel:
   78 of 96 leaks in A. Vetting (F) cuts the leaks (63 of 179 leagues heard), but mostly by making leagues smaller:
   164 of 179 never got a second member.
4. **Retaliation is decisive for harm, not for success.** Halving the captain's enforcement (D) cut losses and hunger
   deaths, but no league won more.
5. **Outside support did not bind.** A court petition needs at least two members, and most leagues never had two.
   So E's shield was rarely reached: the court struck 16 league petitions in E against 9 in A. That arm tests
   nothing until coordination works.
6. **Members were seldom better off, even without a concession.** In A, 42 leagues left members' households better
   off than the paired run, mostly by concealing grain together. There is no mutual aid, shared store, warning
   network or joint protection among members, so the experiment measures only one narrow kind of collective success.
   That is the gap the review predicted.

## Status against the collective-power stages

| stage | status in this prototype |
|---|---|
| organisation | implemented, but two thirds of leagues stay one person |
| coordination | weak: compatible decisions only via the organiser's choice; nobody recruits |
| information security | absent unless imposed (B, C) or bought with smallness (F) |
| collective action | represented (conceal together, petition, back a rival, rise, leave together) |
| enforcement | not shown: 1 captain driven out and 1 concession in about 1,300 leagues across arms |
| durable power | not shown |

## Bugs found and fixed while running the arms

- A market offer from a household that had since left crashed the next buyer. Stale offers are now skipped.
- A convicted man could flee his fine before the court's news spread, which crashed the news. His village is now
  noted first.

Neither changes the frozen baselines (`test_frozen_baselines_unchanged` passes).

League record fields for checks (`Resistance.report()["leagues"]` and `experiments.league_dossiers`): `founder`,
`joined`, `quit`, `approached`, `informer`, `informer_was`, `informer_trust`, `heard_after`, `acts_at`, `outcome`;
dossier adds `declined`, `declined_why`, `member_responses`, `court`, `wealth_vs_no_league_kg`, `better_off`,
`hunger_deaths`, `hunger_deaths_no_league`.

# The living region (step 4 of the visual prototype)

`data/region_living.toml` extends the resistance world (same world id, so the same seed gives the same people) and
`realm/living.py` adds three things. `region.toml` and `region_resist.toml` never reach this code; the frozen digests
are unchanged.

## Honest weekly whereabouts

At the start of every week of the regional clock, `Living.week` notes where the simulation has every represented
person: `region.people[...]["location"]`, kept as changes only, plus when they stop being represented and the record
that ended it (death, leaving). `whereabouts(person, week)` returns:
- the place, on the basis "residence recorded by the simulation";
- the records that involve them that week, each with a site taken only from the record: a market purchase is at the
  market, a robbery on its road, a ruling at the court;
- otherwise "not simulated this week".

`within_week` always says that position, route and hour are not simulated. The realm acts once a month, in the
month's last week, so most weeks honestly have no activity. Nothing is interpolated: a person at home one week and
at market the next has no known route. `Living.export()` gives the viewer plain data: weeks, buildings and residences.

## Decisions by all eligible adults

With `all_adults`, a grown dependant in a hungry household faces hunger through the same situation and the same
`mind.decide` as the head. Holdings decide what each can do: a dependant owns no land to sell and no goods to buy
with, but can beg, work for food, steal, endure or leave alone (`left_alone`: one person, not the household).
Relief from kin, a lender, the lord or the community is given to a household, so it can be asked once per household
per month. Without that rule, each adult's petition brought another dole: the first runs did that, and it cut
hunger deaths implausibly.

10 seeds, paired against `heads_only` (the same worlds, dependants do not decide):

| | living | heads only |
|---|---|---|
| adult-years with a decision of their own: heads | 99% | 99% |
| adult-years with a decision of their own: other adults | 80% | 71% |

Hunger deaths fell by 3.2 (6 seeds down, 3 up). Households leaving fell by 3.2 (8 down). People leaving alone rose
by 2 (10 of 10). People deciding with no holdings of their own mostly begged (372 times in seed 1), endured
(146) or worked for food (66). The 20% of
other adults with no decision in a year were people whose household was never hungry: the other situations open to
them (insecurity, oppression) arise only at some times.

## Buildings and a seat that can be fortified

Every household's house, the lord's hall and the market place get a stable id (`bld:NNNN`) at the founding record
(`buildings_laid_out`). Each building carries a provenance, a coverage note and the records that changed it. A house
is empty only when its household has gone; it points at the record that emptied it.

A hall is fortified only through records:
1. The lord decides to (`seat_exposed`, quarterly after raids in his village). He needs control of at least 400 kg
   of grain and his office.
2. Each month he demands days of work of up to 4 tenants under the manor's labour right. Each tenant decides
   through the ordinary order decision.
3. Every day worked is fed from the stores he controls.
4. After 24 demands complied with, the hall is fortified (`seat_fortified`). The lord then decides whether his
   tenants may drive their beasts inside the palisade when outlaws come (`shelter_tenants`, chosen in 7 of 10 seeds).

A fortified hall defends only through the people in it: the able adults of the lord's household and his followers,
times `wall_factor` (a model assumption). `test_a_wall_holds_nothing_without_people` checks that.

Every lord fortified, at months 25 to 96. Paired against `no_fortify`, losses to raids in the manor village fell by
0.5 per run (3 seeds down, 1 up). The hall held 35 raids in all, but most of them would have been driven off by the
village watch anyway. Hunger deaths rose by 0.7 (4 up, 1 down): the grain fed to workers is grain not available
for relief. Small effects, but each traceable to a record.

## Not simulated (said, not drawn)

- Positions, routes and hours within a week.
- Weekly work. The realm acts monthly; Ashford's weekly work, gossip and family lines are not here.
- A watch has no building: it is an arrangement between people.
- Fortification materials: timber and earth are assumed to come from the lord's land.
- Garrisons beyond the lord's household and followers. A castle needs more than a palisade.

## Where the all-adults hunger gain came from

Living vs `heads_only`, 10 seeds, per run. The 3.2 fewer hunger deaths come from **more people asking and working**, not from better
access to institutions:

- `beg` decisions 3,927 vs 1,281; `work_for_food` 1,089 vs 721.
- Extra grain reaching hungry households: work for food +330 kg, gifts to beggars +173 kg, theft +114 kg (paid by the victims),
  relief through lord petitions +103 kg (and the reeve skims those).
- Relief is still once per household per month, so the gain is not repeated doles.

The fortification trade-off (0.5 fewer raid losses, 0.7 more hunger deaths) is kept as a result: a defensive investment can leave
people worse off.

## Mutual aid: a temporary grain agreement

Separate experiment (`data/region_aid.toml`, extends the living pack; `realm/aid.py`; `experiments.aid_experiments`). The league
baseline and every earlier pack are unchanged (frozen digests pass). No institution, granary office or guarantee is built in.

- **Forming.** Any head in a village with known hungry neighbours may decide `propose_pooling`. Neighbours the proposer trusts are
  asked; each decides `join_pool` / decline. Fewer than two members and it ends.
- **Putting in.** Each autumn every member decides `put_in` (10% of what they hold above a year's need) or `hold_back`. Inputs:
  their trust in the keeper and what *they believe* others put in.
- **Knowing.** The keeper sees every contribution. Other members see one with chance 0.4 and otherwise hear it through gossip
  (trust >= 0.3). Nobody reads another household's store. Beliefs are kept per pool and season, and withdrawals are known
  the same way (an earlier version read the pool's tally for "who took": a truth leak, fixed).
- **Asking.** `ask_the_pool` is a hunger option (once per household per month). The keeper decides give / give part / refuse,
  using what the keeper knows of the asker's contributions, the pool size and past takings. Refusal leaves a grievance and lost
  trust; a gift leaves gratitude.
- **The keeper.** Each month the keeper may decide to take for themselves; members may see it.
- **Meetings.** After each autumn every member decides stay / accuse a free rider / accuse the keeper / leave / call to end. A free
  rider accusation is heard by the keeper (put out / defend / let it pass). Accusations can be false.
- **Ending.** A call to end, too few members, or a keeper gone with nobody willing to take it up. The grain left is shared out by the
  keeper's own tally, in proportion to gross contributions (withdrawals not subtracted); any remainder stays with the keeper. The
  rule is recorded on `pool_ended`; `shareout_net` is the alternative.

Not in this layer (next): retaliation, informers, private organising, secure leadership. Contributions, refusals and disputes do
change trust and memories, which later decisions read.

### First results, 10 seeds, paired against `no_aid` (superseded below)

The 72% information figure and the "takers who put nothing" count in this table are wrong measures: beliefs were compared with
whichever pool first held the household, and the count mixed outsiders, poor members and keepers. See the controlled arms.

| | |
|---|---|
| pools proposed | 45 (2 nobody joined) |
| outcome | 20 still running, 16 shared out at a member's call, 5 too few left, 2 keeper gone, nobody took it up |
| lasted 3+ years / new keeper | 30 / 2 |
| grain put in | 5,837 kg (751 hold-backs, 197 refusals to join, 31 left) |
| grain given | 4,107 kg (members 2,348, non-members 1,759); 119 asks, 17 refused |
| keeper took for own household | 1,173 kg, in 14 of 45 pools |
| pools where someone took without putting in | 37 |
| disputes | 72 (53 accusations true, 19 false) |
| beliefs about who put in, right | 72% |
| hunger deaths | +0.7 per run (3 seeds up, 1 down) |
| alive at end | -1.6 (5 seeds down, 0 up) |
| households left | +0.8 (3 up, 0 down) |
| member households' grain at end | -395 kg (9 of 10 seeds down) |

The agreement forms easily and mostly lasts, but as modelled it does **not** make people better off. Grain put by in good years is
spread to non-members and the keeper, free-riding is common, and the 10% share sits idle in the store rather than in the household
that put it there. Results: `/mnt/project-files/history-engine/realm/aid-results.json`.

### Controlled arms: why members end up worse off

Each arm changes one thing; all are paired with `no_aid` on seeds 1-10 (`experiments.AID_ARMS`). These are experiments, not rules
proposed for the world. Members = households ever in a pool in that arm's run, followed the same way in the no-aid run.
Results: `/mnt/project-files/history-engine/realm/aid-arms-results.json`.

| arm | change | village hunger deaths | members' grain at end | others' grain at end | member net kg | keeper net kg |
|---|---|---|---|---|---|---|
| A | none (control) | +0.8 (3 up, 1 down) | -330 (7 of 10 down) | -125 | -14 | -15 |
| B | members first | +2.0 (5 up, 1 down) | -297 | -391 (9 of 10 down) | -9 | +5 |
| C | outsiders' budget 25% | +1.3 (5 up, 1 down) | +38 (6 of 10 down) | -147 | -11 | +5 |
| D | keeper can be voted out | +0.8 (2 up, 1 down) | -321 | -122 | -17 | -16 |
| E | everyone sees everything | +1.0 (4 up, 1 down) | -375 (8 of 10 down) | -261 | -9 | -23 |
| F | share-out net of withdrawals | identical to A to within 0.1 kg | | | | |

Where the grain goes (arm A, 10 runs): 6,222 kg put in; 2,240 kg to members, 2,113 kg to outsiders (25 households), 1,531 kg to
the keepers' own households, 361 kg shared back. The pools lose no grain: what members lose is about what goes to outsiders.

What the arms show:

- **"Free riders" were poor members.** In A, 27 member households took grain without ever putting any in (1,768 kg). All 27
  never had enough spare at an autumn to put anything in. No member who could have put in held back and then took. The pool
  works as insurance from better-off to poorer neighbours; "members' grain" counts that as a loss. Free-rider accusations
  (46 of 50 disputes "true") are accurate about the fact and blind to the reason.
- **Outsider access is not the problem for survival.** Holding grain for members (B) refused 93 outsiders' asks; members were
  no better off and outsiders' grain fell in 9 of 10 seeds. A budget (C) is the only arm where members' grain is roughly even,
  and village deaths still rise.
- **Capture is real but not central.** Keepers took for themselves in 13 of 46 pools; on average a keeper household still ends
  about 15 kg down, because keepers also put in most. Letting members vote a keeper out (D): 17 challenges, 3 keepers replaced,
  keeper takings down 12%, no change in outcomes.
- **Information does not drive disputes the way expected.** Scoped correctly, no held belief about a contribution is ever wrong:
  this model has no lying or misreading, only not knowing. Fellow members knew 81% of contributions. Full knowledge (E, 97%)
  raised disputes 50 -> 62 and exits 24 -> 31 and changed nothing material.
- **Crowding out is small.** With pools, hungry people ask the pool 133 times and petition the community 72 times less (relief is
  once per household per month); begging, work and theft barely move. Hunger decisions overall +107 of ~8,100.
- **Deaths.** Differences are 1-2 per run with mixed seeds; 10 seeds cannot separate them from the divergence any change causes.

Conclusion so far: the pool survives as a social arrangement and moves grain from those with surplus to those without, but no
single change tested here makes it raise welfare. It only redistributes a year's surplus among neighbours who mostly share the
same bad years. Whether it can help without a cooperation bonus probably depends on what it could do that a household alone
cannot (risks that hit one household and not its neighbours, buying in a cheap year), which is not in this model yet.

Model limits named: contribution beliefs can be missing but never false; deaths are too rare at this scale to measure welfare,
so grain and hunger decisions carry the comparison.
