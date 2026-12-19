# PHH Zenodo dataset: provenance manifest and filtered size (exploratory)

Machine-readable version: `phh_zenodo_manifest.json`. Sample counts: `phh_zenodo_sample.json` (made by `research/phh_zenodo_sample.py`).

**Source.** Zenodo record 24632964 (concept 10796885), DOI 10.5281/zenodo.24632964, published 2026-11-28, creator Kim, Juho (uoftcprg). Licence CC BY 4.0, so any use or redistribution carries the attribution line in the JSON. File `data.7z`, 13,924,073,951 bytes, md5 e65f9f4f5cfd45edcc8a180985d3c87e.

**What was downloaded.** Not the archive. About 39 MB in total: the 7z headers (to list all 291,414 files) and the first 6 MB of six compressed blocks, decompressed to about 560 MB (743K hands) for sampling.

**Contents.**

| Part | Files | Uncompressed | Use for us |
|---|---|---|---|
| ACPC bot logs | 245,116 | 228.7 GB | none (heads-up or 3-player bots) |
| HandHQ 2009 online cash NLHE | 36,210 | 27.8 GB | main candidate, needs filtering |
| Pluribus | 10,000 hands | small | already have it (GitHub subset) |
| WSOP and single hands | 84 files | small | none |

HandHQ sits in 7 compressed blocks (53-59, 1.86 GB), so it can be fetched without the other 12 GB.

**Filtered estimate (HandHQ, about 36M hands).**

| Filter | Hands |
|---|---|
| 6-max table, stacks known | about 21M |
| 6 players seated, all stacks >= 80 bb (our setting) | about 1.6M |
| ... with hole cards shown at showdown | about 0.19M |

Per site: IPN unusable (stacks missing on 99.9% of hands); ONG has no seat count field and no hand with 6 players in the sample (likely shorter tables, inferred only); PTY gives most strict hands (~1.1M); FTP ~0.38M; PS ~0.19M (mostly short stacks); ABS not sampled. Rates come from one stake per site, so treat the numbers as +-2x.

**Filtering decisions.** NT only; six-max from `seat_count` where present, otherwise inferred and labelled inferred; drop unknown stacks; strict set = 6 players and >= 80 bb. Hole cards exist only at showdown, so imitation targets are a biased subset; behavioural statistics can use all hands. All of it is provenance `historical` and never mixed with solver targets.
