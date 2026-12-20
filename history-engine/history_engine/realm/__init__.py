"""Realm prototype: one person schema for every rank, holdings-based decisions, institutions and orders.

A small generated hundred (two villages and a market place) where the manor, the hundred court and the
village community are entities with offices, members, stores and rights. Every person, from beggar to lord,
is a `people.village.Person` and chooses with `people.mind.decide` (through an adapter, never modified);
what differs between them is what they hold, what they can reach, what they believe and what others will do
for them.

Built on the Regional Society Test R1 (`history_engine.region`): its Region, shared `settlements.Economy`,
weekly clock and ledger are the only world state. The clock is the regional prototype clock, not the
engine's authoritative clock (milestone 4 is out of scope). See docs/realm-prototype.md.
"""
