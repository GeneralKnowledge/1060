# DreamForge (experiment)

CPU-only tools that turn a picture into a painting you can watch being made, and into a layered hybrid SVG. Fusion of
several pictures (Bonsai-9B writes the brief, Z-Image-Turbo draws) is in `fusion.py` and gets wired in after the
8-photo image-to-text-to-image baseline in `../i2t2i/` shows how well the 9B describes and judges.

## Painting Studio (`studio.py`)

```
python3 studio.py IMAGE OUT_DIR --colours 8 --complexity 0.5 --texture 0.7 --seed 1
```

The core output is **`ops.json`, the ordered list of painting operations** (ground, strokes, small marks, a final
surface pass). The renderer paints only by executing these operations, so:

- `painting.png` is `replay(ops.json)`; `tests/test_process.py` checks that byte for byte.
- `player.html` (self-contained) draws the same operations in the browser: play, pause, step, rewind, speed, scrub,
  jump to the end of any stage, and a panel with each step's stage, layer, colour, brush, direction and purpose.
- `keyframes/phaseN.png` are the replay at the end of each stage.

Stages: tone the canvas, block in the large colour areas, main shapes, shadows and highlights, smaller shapes,
finishing details, final brushwork texture. Within a brush pass strokes go background, environment, main subject,
foreground, then shadows, then highlights.

Controls, independent of each other:

| Control | What it changes |
|---|---|
| `--colours` 5 / 8 / 12 / 20, 0 = original | Palette (importance-weighted, darkest and lightest kept). `palette.json` gives each colour a role (main background, light, mid-tone, shadow, highlight, accent), a name, its area and how many operations use it. `mixing.json` gives a starting mix from 10 beginner tube paints (Kubelka-Munk estimate, with its colour error). |
| `--complexity` 0..1 | Shape merging (small specks join neighbours, so a branch of blossoms becomes a few groups), number of brush passes, the detail pass, small marks, texture amount, layer segments; also sets the suggested skill level. |
| `--texture` 0..1 | Paint surface: relief, bristle streaks, canvas weave, grain. |

Browser check: `node tests/check_player.js OUT_DIR && python3 tests/compare_player.py OUT_DIR` draws the player at
each stage end in headless Chromium and compares with the Python keyframes. On the blossom test photo: identical at
stage 0, mean difference 0.3 to 2.0 levels of 255 and SSIM 0.95 to 0.99 later. The gap is anti-aliasing (OpenCV vs
canvas), not different strokes.

## Oil painting + hybrid SVG (`convert.py`)

```
python3 convert.py IMAGE OUT_DIR [--set vector_detail=0.7] [--mask main-subject=fix.png] [--texture-intensity 0.5]
```

Default profile `profiles/oil_painter.json`. Stages, each cached by its inputs: prepare (source copied untouched),
oil, layers (background, environment, main subject, foreground, fine details; masks can be corrected by hand),
vectors (3 scales, path budget 20k), assembly. The SVG is vector colour shapes per layer plus one embedded JPEG of
brushwork texture, clipped to each layer and blended with overlay; `desc` in the SVG says which is which.

Next phases: the SVG from the operation list, lessons generated from the operations, materials guide, photo feedback.

Test images: `tests/frozen_set.json` lists 20 generated images (fixed prompts and seeds). Unsplash photos are for
internal testing only: never commit or publish them.
