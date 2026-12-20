# World History Store, W1 (parked)

Design and audit: https://claude.ai/artifact/H5YRJqGpa3v9tn315XJ6Vb (thread "Design the World History Store").

**Status: parked.** On 2026-12-20 (19:03Z) the user decided the history-store experiments wait until the
unified person, holdings and imperfect-belief proof is done. W1 was built and run before that; this branch keeps it
so it isn't lost. Requirement recorded for later: the store must preserve who knew what, why they acted, what
alternatives they had and how the consequences developed.

## What W1 is

`history_engine/store/`, beside the village, changing no village behaviour:

- `codec.py`: the whole world state as plain, versioned JSON (shared references kept, sets canonical); about
  0.3 MB compressed at 1070.
- `store.py`: one directory per timeline: `manifest.json` (model version = village model + hash of engine
  sources and packs, seed, inputs, file hashes), `segments/yNNNN.seg` (one per world-year, independently
  compressed blocks of JSON lines), `snapshots/uNNNNN.bin` (every 5 years), `index.sqlite` (items, roles,
  causes both ways, local-to-stable ids, identity rows with dated spans). Records become self-contained (their
  state changes attached), with ids built from what the event is, so two timelines share ids until they differ.
  Branches hold only what follows the fork and read the shared past from the parent. A different model version
  is refused on restore.
- `w1.py`: the experiment (`python -m history_engine.store w1 --seeds 1 2 3`, about 9 minutes on 4 CPUs).
- One village fix: `mind.not_taken` iterated a set, so the "option passed over" text depended on Python's
  string hashing (133 of 1,655 records differed between two processes). Now sorted; the simulation itself was
  already process-independent.

## Results (England 1066 pack, no world feed, 1060-1160, seeds 1-3)

| Check | Seed 1 | Seed 2 | Seed 3 |
|---|---|---|---|
| Restore 1100 snapshot, run to 1160: same ledger (61 years) and same later snapshots | yes | yes | yes |
| Load 3 random months from snapshot: same state hash | 3/3 | 3/3 | 3/3 |
| Random ordinary person's life from the index: all their records found | yes (Wulfrun, 241 lines) | yes (Ordgar, 422) | yes (Wulfrun from Willesborough, 110) |
| Blocks read for that life / all blocks | 164/681 (24%) | 171/672 (25%) | 42/647 (6%) |
| Longest sampled cause chain traced from disk, same roots as in memory | 83 lines, yes | 245, yes | 20, yes |
| Fork at 1100 with one input (injury, Mar 1100): nothing before 1100 in the branch, shared past read from parent, diverges in 1100 | yes | yes | yes |
| Other model version refused | yes | yes | yes |
| Checks run in a fresh process (different string hashing) | yes | yes | yes |

Costs, seed 1: 1.63 s per world-year (simulation 1.09, writing 0.05, snapshots 0.45); peak memory 423 MB;
storage 4.1 MB segments, 28.8 MB index, 42.8 MB snapshots.

## What W1 found

1. **The village keeps its whole history in memory**, so snapshots grow with time: 4.4 MB at 1160, of which
   0.9 MB is the world's state and the rest is the records and ledgers the village still holds. That is why
   snapshots are 10x the ledger and cost a quarter of run time. Next step when resumed: once a year is written,
   the village drops it from memory and reads old records through the store.
2. **The index is too big** (7x the ledger): text ids and an entity row for every mention. Integer ids and
   indexing only named roles would shrink it.
3. **In a 60-person village one long life touches a quarter of all blocks**, because blocks are in time order
   and an active person appears every month. The under-10% target needs per-person clustering, or a larger world
   where any one person is a smaller share.
4. Loading a month re-simulates from the nearest snapshot (deterministic, checked), rather than applying
   recorded changes; about 19,000 of 55,000 logged changes per run (seed 1) name no record, so the changes are not yet
   complete enough to apply.
5. Identity spans are dated by month but don't yet name the record that changed them.
