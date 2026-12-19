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
| `poker/representation/` | C0: layer 1 exact state (lossless packing), layer 2 strategic features, stratum tags |
| `sng/` | Six-entrant Sit & Go simulator: schedule, payouts, ICM, complete histories, independent replay, paired runner ([sng/README.md](sng/README.md)) |
| `tournaments/` | Seat rotation, duplicate decks, parallel runner, E1 gate, throughput benchmark, leaderboards, Hall of Fame, decision recorder |
| `benchmark/` | Protected held-out opponents and tables (seeds 500-999); never imported by `poker/` or `training/` |
| `research/` | C1 feature analysis, report renderers |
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
- Seed ranges (`experience/seeds.py`): 1-449 development evaluation, 450-499 reserved for confirmation, 500-999 held-out benchmark, 1000-2999 legacy (used for tuning and ad-hoc evaluation before M3; refused for new runs), 3000-9999 in-training monitoring, 10000 and above training data.
- Held-out opponents load only with `allow_heldout=True` (benchmark runs); a test fails if `poker/` or `training/` mention the benchmark.
- E1-A is frozen: a test fingerprints a short E1-A match from the M1 gate commit.
- Promotion: lower 95% bound of the paired generalisation difference against the champion above zero, and not significantly worse on any held-out table (`tournaments/hall_of_fame.py`).

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python -m tournaments.benchmark --decks 300 --workers 1 4
.venv/bin/python -m tournaments.e1 --decks 17000 --seed 1 --out results/e1_gate_seed1.json
```

```bash
.venv/bin/python -m tournaments.leaderboards --decks 2000      # population, development, generalisation boards
.venv/bin/python -m tournaments.record --decks 3000             # C0: log E1-A decisions (dev tables only)
.venv/bin/python -m research.c1_features results/c0_decisions.npz results/c1_features
```

```bash
.venv/bin/python research/sng_baselines.py --port 8090 --blocks 500   # SNG baselines (E1-A, SHARINGAN), dev seeds 31-34
.venv/bin/python research/sng_sharingan_compat.py --port 8090         # SHARINGAN in tournaments: refusals, repairs, replay
```

`tournaments.e1` seats the subject with Random, Calling station, Tight, Aggressive and
Balanced, then the control (Balanced) in the same slot on the same decks, and reports both
gate tests: profit (lower 95% bound above zero) and non-inferiority against Balanced
(lower bound of the paired difference above -5 bb/100).
