# Asset factory proof: MedievalVillageKit in headless Blender

First look at [MedievalVillageKit](https://github.com/danielgruginski/MedievalVillageKit) (CC0) as the
living atlas's asset factory. Run in a cloud container with `pip install bpy==4.4.0 "numpy<2"` (Python 3.11);
no Blender GUI and no .blend from the kit (it isn't in git).

Setup of the kit copy (at `/home/user/mvk-work/MedievalVillageKit`, paths are hard-coded in the scripts):
1. Replace the kit's Windows root `E:\Unity\Projects\GameArtGeneration\MedievalVillageKit` with the copy's path in `src/`.
2. In `src/modules/vk_mod_paving.py` rename `noise as _pnoise` to `noise as _pvnoise`: the kit's modules share one
   namespace and this import replaces vk_helpers' `_pnoise` function (thatch roofs then fail).

Run in order:
- `boot.py 512`: loads `src/` as Blender texts, makes the `VillageKit` scene, runs every texture generator at 512 px,
  builds the kit (`full_rebuild`, `rebuild_nature`, ~3 min) and saves `boot.blend`. Images and materials get fake
  users, or Blender drops the unused ones on save.
- `build.py`: materials (`apply_pbr_all`, net, goods), 14 buildings (hovel x3, longhouse, pigsty, sheepfold, smithy,
  inn, watermill, granary, barn, chapel, tower house, windmill) and 5 trees, an orthographic camera at 60/45 degrees,
  Cycles CPU render, glTF export of the sample (55 MB).
- `leaves.py`: paints the leaf atlas and its height map, then the nature materials (the trees are black without it).
- `ov.py`: re-renders the overview and a trees close-up.

Known gaps: herb plants (wild garlic, yarrow) still use blank stand-in materials; textures at 512 px, not the kit's 1024.
