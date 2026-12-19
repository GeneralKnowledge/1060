# Six-entrant Sit & Go simulator

First milestone of the tournament track: a validated single-table SNG simulator, complete tournament
histories, and reproducible results for the frozen reference agents (E1-A and the SHARINGAN B-local
blueprint). No new agent or neural architecture is part of this milestone.

| File | What |
|---|---|
| `config.py` | `SNGConfig`: entrants, starting stack, blind/ante levels, hands per level, payouts, buy-in. Presets `standard` (antes from level 5) and `noante` |
| `engine.py` | `play_tournament`: runs one SNG around PokerKit hands; writes the complete history |
| `replay.py` | `check_history`: replays a history from the record alone (no agents) and re-derives every tournament decision |
| `icm.py` | Malmuth-Harville ICM equity |
| `runner.py` | `run_sng`: seat rotations, paired seeds, parallel workers, metrics with 95% intervals; `paired` for slot-by-slot comparisons |

## Rules

- Six entrants, equal stacks (1500), no rebuys or add-ons, eliminated players leave, last player wins.
- No-limit Hold'em with full post-flop play. PokerKit (tournament mode) plays every hand: betting order,
  minimum raises, all-ins, side pots, settlement, and short stacks posting partial antes and blinds.
- Levels rise every 10 hands (no clock in a simulator); past the last listed level blinds and antes double
  every level, so every tournament ends. Reaching `max_hands` is an error, never a result.
- Antes are per player. PokerKit 0.7.8 silently ignores big-blind antes given as `{seat: amount}` (the
  ante is "posted" but no chips move), so the schedule uses classic per-player antes only.
- Payouts are configurable; default top three 50/30/20 of the prize pool (6 buy-ins, no rake).
- Button: moves to the next seat that still has chips; the next two live seats post the blinds (a
  simplified moving button, no dead button or missed-blind rules). Heads-up the button posts the small
  blind and acts first preflop.
- Players busted in the same hand: the smaller starting stack finishes worse; equal stacks share the
  places (mean place) and split those prizes.

## Reproducibility and pairing

- Hand `h` of tournament `t` under seed `s` uses deck `sng_deck(s, t, h)` (domain-separated from the cash
  decks). A block = the same tournament played six times with the seats rotated, so every entrant starts
  from every seat on the same cards. Intervals are over blocks.
- Agents are created fresh for every tournament from seeds derived from (seed, t, rotation, entrant);
  all-in equity samples use their own derived seed. Results and history files are byte-identical whatever
  the number of workers (`tests/test_sng_simulator.py`).
- Seeds follow `experience/seeds.py`: legacy 1000-2999 refused, held-out 500-999 only with
  `allow_heldout`, confirmation 450-499 only with `allow_confirm`.

## History format (`sng-history/1`, one JSON object per tournament, `.jsonl.gz`)

Config, seed, tournament, rotation, seating (`seating[seat] = entrant`), and per hand: level, blinds and
ante, button, seat order (PokerKit index order, button last), entrants, starting stacks, antes and blinds
actually posted, all hole cards, board, burn cards, every action `[street, index, kind, amount]`, payoffs,
all-in-adjusted payoffs, showdown flags, players busted, tournament stage, and ICM equity before the hand.
Then finishing places and payouts, and a digest. Histories are scoring-side records (all cards); agents
only ever see `Obs` (own cards + public information).

## Metrics

Primary: win rate, average finishing position, payout return (prize per buy-in; 1.0 = break even).
Secondary: chips won in bb/100 and all-in-adjusted bb/100 (each hand counted at its own big blind),
finishing distribution, by tournament stage (early / middle / late = bubble and in the money / heads-up:
hands, bb/100, ICM tournament equity gained per tournament) and by own stack depth. Stage equity adds up
exactly to the ROI (checked by a test).

Stage rule: heads-up = 2 left; late = 4 or fewer left (bubble and in the money with a top-3 payout);
early = 5-6 left with an average stack of 25 bb or more; middle = 5-6 left with less.

## Known limits of the reference agents in tournaments (not fixed: both are frozen)

- E1-A is a cash-game agent: no ICM, no push/fold logic. Its range code assumes seat 1 is the big blind,
  which is wrong heads-up (seat 1 is the button there).
- SHARINGAN B-local is a 6-max 100 bb cash blueprint. Its server has no antes: tournament requests send the
  blinds actually posted and stacks after the ante, so the ante money is invisible to it. A player all in
  for the ante alone is sent as a 1-chip stack (the server refuses 0). Three to five players are played as
  6-max with phantom early folds (the server's own handling); stacks over 150 bb hit its cap guard.
  `research/sng_sharingan_compat.py` counts how often each of these happens.
