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

Living region (realm step 4, default pack `region_living.toml`): the exporter also writes `data/weeks.json`, and the
client then steps by week (Left/Right week, Up/Down month). People are drawn in their recorded settlement every week
(at home: where in it is not simulated) and moved only by a record that week: the market, a road, the court, work on
the hall. Buildings use the simulation's ids; the hall's palisade appears only from the fortification records.
`--week=N` opens a week. Gate A also prints Gate B checks that the exports can answer.

## People as baked body sheets (experimental, `--people=sprites`)

The 3D figures (figures.gd) stay the default. With `--people=sprites` the client draws everyone with one MultiMesh
of billboards cut from a shared atlas of body shapes (`sprite_people.gd`, `shaders/sprite_person.gdshader`). The atlas
stores a shade and a colour slot per texel, not colours; each person gets a palette row filled from the same seeded
`Figures.recipe`, so a person keeps their colours in both modes, and the texture is the same size for 100 people or
5,000. Placement, fading and picking use the same rules as the figures (an empty marker node per person keeps the
id and position). Sex, age, life stage and household kind come from the simulation; body shape, beard, apron,
facing and the idle loop are renderer-only, seeded from the person's id.

The atlas is generated, not committed: `python tools/pack_bodies.py <bake dir> kit/bodies` packs a bake of shaded +
flat material-id frames (19 bodies x 8 facings x 4 idle frames). The bake used for the first test came from the
Emberglass folk baker, which has no licence: its driver and frames are kept outside the repo (private test only).
Without `kit/bodies/` the switch falls back to the 3D figures.

Cost test: `--bench=N --isolate --size=120` adds N renderer-only copies of the village's people, hides the land,
and prints one `BENCH {...}` line (frame times, draw calls, primitives, memory). Copies exist only under `--bench`.
