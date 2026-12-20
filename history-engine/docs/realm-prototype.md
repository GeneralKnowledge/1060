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
