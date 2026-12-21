# Asset provenance (living atlas client)

Where each generated asset the client loads comes from. None of these files is committed: each is built locally.

| Asset | Built by | Source artwork | Licence / status |
|---|---|---|---|
| `kit/kit.glb` (buildings) | `visual/asset_factory/` (headless Blender) | MedievalVillageKit (danielgruginski/MedievalVillageKit) | CC0 |
| `kit/bodies/atlas.png`, `kit/bodies/bodies.json` (people, `--people=sprites`) | `tools/pack_bodies.py` (this repo, our code) from a bake | **Derived from Emberglass** (YayaBud/emberglass, `build_folk.py`), baked with a private driver | **Private-use asset; source artwork not redistributed.** Emberglass has no licence file; no open-source licence is claimed for the derived artwork. Permission from the author not yet asked. |
| `data/*.json` | `python -m history_engine.atlas` | the simulation | ours |
| fonts (Alegreya) | committed | Huerta Tipográfica | OFL |

Rules for the people atlas:
- The bake driver and its frames stay outside the repository (kept in the project's private files, folder `emberglass-UNLICENSED/`).
- `bodies.json` carries a `source` line naming where the bake came from; `pack_bodies.py` copies it from the bake.
- A bake made from other artwork (our own, or licensed) can replace it with no code change: same frame layout (shaded + flat material-id frames, 8 facings), repack with `tools/pack_bodies.py`.
- Before any public release, either get the Emberglass author's permission or replace the bake.
