# SNG milestone 1: simulator validation and frozen baselines (2026-12-19)

Cloud CPU only (4 cores), dev seeds 21 and 31-34. SHARINGAN = B-local-2e10 blueprint (sha256
cac88851…), served locally, blueprint only (no search). E1-A frozen (fingerprint test unchanged).
Full tables: [baselines_tables.md](baselines_tables.md); raw numbers and every tournament digest:
[baselines.json](baselines.json). Full histories (92 MB, 20,400 tournaments) are kept outside git, in the
project files under `poker-sng/histories/`.

## Is the simulator trustworthy?

| Check | Result |
|---|---|
| Independent replay of every history (fresh PokerKit, recorded cards and actions only, no agents; re-derives stacks, button, schedule, eliminations, places, payouts, ICM) | 20,400 tournaments, 1,539,781 hands, **0 problems** ([history_replay_check.json](history_replay_check.json)) |
| Chips conserved every hand and every tournament; places 1-6 handed out; payouts = prize pool | asserted in the engine on every hand, and re-checked by the replay |
| Same seed, different worker count | identical results and byte-identical history files (test) |
| Separate reruns of the same lineup | identical digests (E1-A `df2f14f4c0313e96`, control `8ef5fa3154c27de4`, run twice an hour apart) |
| Symmetric tables (six copies of one agent; every slot should get about 1.0) | 6 x E1-A: 0.951-1.030; 6 x SHARINGAN: 0.963-1.017; every 95% interval contains 1.0 except one E1-A slot at 0.951 [0.904, 0.998], which is what six intervals give by chance (both runs share seed 34's cards and both have slot 4 lowest) |
| Rules tests (`tests/test_sng_simulator.py`, 16) | antes and blinds posted short, heads-up order, ties, button movement, eliminated players never dealt, tampering caught, ICM values, seed policy |
| SHARINGAN compatibility in tournaments ([sharingan_compat.json](sharingan_compat.json)) | 0 refused requests, 0 server repairs, 0 fallbacks, reproducible, median 0.8 ms per decision; in the baselines 1,635,360 SHARINGAN decisions with 0 adapter fallbacks |

Bug found and fixed on the way: the first baseline run stopped when a player was all in for the ante
alone; the server (which has no antes) expected that player to act. The adapter now inserts that
player's 1-chip all-in call (`test_sharingan_request_inserts_ante_allin_call`), and a state the server
still cannot express (both blinds all in on the ante) gets a counted passive action. That never happened
in the baselines.

## Baselines

Payout return = prize per buy-in (1.0 = break even, no rake; a win pays 3.0). 500 blocks = 3,000
tournaments per lineup (300 blocks = 1,800 for the last two families). 95% intervals over blocks.

**E1 development table** (slot 0 + Random, Calling station, Tight, Aggressive, Balanced; seed 31, standard schedule with antes):

| Slot 0 | Win rate | Avg finish | Payout return | bb/100 |
|---|---|---|---|---|
| E1-A | 0.386 | 2.36 | 1.724 [1.680, 1.769] | +83 |
| Balanced (control) | 0.324 | 2.57 | 1.569 [1.525, 1.612] | +46 |
| SHARINGAN | 0.255 | 2.60 | 1.495 [1.455, 1.534] | +28 |

Paired on the same cards and seats: E1-A minus control +0.156 [+0.100, +0.211]; E1-A minus SHARINGAN
+0.230 [+0.175, +0.284]; control minus SHARINGAN +0.074 [+0.021, +0.126]. Without antes (seed 32): E1-A
1.695, SHARINGAN 1.490, paired +0.205 [+0.153, +0.258], so hiding the antes from SHARINGAN is not what
costs it here.

**Head to head** (3 E1-A v 3 SHARINGAN, alternating seats, seed 33): SHARINGAN team 1.058
[1.035, 1.082], E1-A team 0.942 [0.918, 0.965].

So, as in the cash game: E1-A exploits weak players better, SHARINGAN is the stronger player against
competent opposition. Neither knows anything about tournaments (no ICM, no push/fold, SHARINGAN's
blueprint is a 100 bb cash strategy), so these are the floor a tournament agent has to beat, not targets.

## What this does not show

- Exploratory baselines on dev seeds, not a promotion test; nothing here touched held-out seeds or opponents.
- The "middle" stage (5-6 players left below 25 bb average) almost never happens at the E1 table, because
  Random and the Calling station bust in the first hands; it does appear at the symmetric tables.
- Blind levels advance by hand count (10 hands per level); a real-time schedule would play differently.
