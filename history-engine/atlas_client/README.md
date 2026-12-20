# Living atlas replay client (Godot 4.4, GDScript)

Draws a realm region run from `data/world.json` + `data/months.json`. It never decides anything: houses,
fields and roads come from the layout, every change from a month record or state. Faded people are drawn at
home because the simulation does not say where they are that month; solid ones are placed by a record.

Build the inputs (not committed: generated):

```sh
# 1. data: from history-engine/
python -m history_engine.atlas --seed 1 --out atlas_client/data          # --layout-seed N moves things, keeps ids
# 2. art: MedievalVillageKit (CC0) built headless in Blender, see visual/asset_factory/README.md,
#    then kitexport.py writes kit.glb (one node per building type and tree) -> atlas_client/kit/kit.glb
```

Run: `godot --path atlas_client` (desktop), or export the "Web" preset (single-threaded, no special headers):
`godot --headless --path atlas_client --export-release Web build/web/index.html`.
Screenshots: `godot --path atlas_client -- --shot=out.png --view=ashby --unit=40 --select=bld:ashby:h006`.

Keys: Space play, Left/Right month, 0 region, 1-4 places, T show the engine's truth on beliefs, wheel zoom,
right-drag or WASD pan, click to inspect (id, provenance, coverage, source, state now, last record).

What it draws, and from what: houses per household kind (kit pieces chosen by the renderer), the hall at the
manor, stores as barns (visual only), parcels, roads, river and fords; trees in woodland cells are placed by
the renderer (labelled renderer-only in the world file). No mill, church or castle: the simulation has none.

Publishing where files are capped (claude.ai artifacts: 32 MiB a file, no .pck): after the web export,
`python web_pack.py build/web --pck-as-text` splits index.wasm into parts and ships the pack as base64 text;
a small loader in index.html joins them when the engine asks. Gate A: `GODOT=... python atlas_client/gate_a.py`
(from history-engine/) exports seeds 1-3 twice, audits every view (`--audit=out.json`: each drawn node carries a
world id or a renderer-only label) and compares frames. Other args: `--story=reg:NNNNNNN` opens a story card,
`--size=M` sets the camera's view size, `--follow` centres on `--select`. Key G lists what is not simulated.
