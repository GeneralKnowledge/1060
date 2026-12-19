# Poker Evolution Lab

A competitive six-max No-Limit Hold'em agent that improves itself through an evolving
population of strategies, self-play and opponent intelligence. Plan and charter:
[Poker Evolution Lab: plan](https://claude.ai/artifact/Ejft2QCi4GP9WLYK6RUBJ1).

Play money only. No bot ever runs on a public poker site. Human games come at M9, only
on a private PokerTH server, and only with the owner's go.

## Layout

| Path | What |
|---|---|
| `poker/environment/` | PokerKit table (`game.py`), what agents may see (`observations.py`), actions |
| `poker/strategy/` | Cards, Monte Carlo equity (phevaluator), ranges, pot odds, bet sizing |
| `poker/agents/` | Agent base, the five E1 opponents, the E1-A mathematical agent, opponent model |
| `poker/evaluation/` | Per-agent metrics and confidence intervals |
| `tournaments/` | Seat rotation, duplicate decks, parallel runner, E1 gate, throughput benchmark |
| `training/` | Population, evolution and PPO (M2 onwards) |
| `tests/` | M0 gate: settlement, side pots, information isolation, replay, duplicate dealing |
| `results/` | Run outputs (JSON) and logs |

## Rules the code enforces

- PokerKit is the only rules engine: betting, minimum raises, all-ins, side pots, settlement.
- An agent's `Obs` holds only its own hole cards and public information. After a hand it
  learns only the cards shown at showdown. `tests/test_m0_simulator.py` checks this.
- Cards come from a seeded deck, so every hand can be replayed, and deck `k` of seed `s`
  is the same for every lineup (paired comparisons).
- Each deck is played once per seat rotation (a block). Confidence intervals are over blocks.
- Seeds 1-999 are evaluation seeds. Tuning uses seeds 1000 and above.

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python -m tournaments.benchmark --decks 300 --workers 1 4
.venv/bin/python -m tournaments.e1 --decks 17000 --seed 1 --out results/e1_gate_seed1.json
```

`tournaments.e1` seats the subject with Random, Calling station, Tight, Aggressive and
Balanced, then the control (Balanced) in the same slot on the same decks, and reports both
gate tests: profit (lower 95% bound above zero) and non-inferiority against Balanced
(lower bound of the paired difference above -5 bb/100).
