# Image -> text -> image on the GTX 1060

A photo goes in, Bonsai-9B (our no-CUDA engine with image input, PR 52) describes it, and Z-Image-Turbo
(stable-diffusion.cpp, CUDA) draws a new picture from the words. The two models take turns on the 6 GB GPU:
the 9B server runs, is stopped, then Z-Image runs.

```
photo ──> serve.py --mmproj (Bonsai-9B) ──> caption + edited caption
                                                │
photo ─────────(img2img start, optional)────────┼──> sd-cli DGL batch (Z-Image-Turbo) ──> new images
                                                │
photo + new image ──> serve.py --mmproj ──> 0-10 match score, "is the change visible?"
```

Per photo there are three images:

| kind | input to Z-Image | what it shows |
|---|---|---|
| `t2i` | the 9B's caption only | how much of the photo survives as text |
| `i2i` | caption + the photo, strength 0.6 | redrawn photo, close to the original |
| `edit` | the 9B's edited caption (one change: season, time of day, style ...) + the photo, strength 0.95 (0.8 kept the photo: the change was seen in 0/8 on the laptop, 2026-12-19) | image editing through text |

The judge is the same 9B, shown both images in one chat. Its scores are only a rough signal, so each run also
scores every photo against a different photo's `t2i` image (`shuffled`): that is what "unrelated" looks like.
`sheet.html` puts the photo and its three images side by side for a human look.

## Why Z-Image-Turbo

- Apache 2.0; 6B single-stream DiT distilled to 8 steps; photorealistic; its text encoder is Qwen3-4B, so it
  reads long, descriptive prompts (CLIP-based SD 1.5 / SD-Turbo cut prompts at 77 tokens).
- Fits 6 GB without streaming weights: DiT Q4_0 3.5 GB + FLUX VAE 0.1 GB on the GPU, Qwen3-4B Q4_K_M (2.3 GB)
  on the CPU (it only runs once per prompt, a few seconds).
- stable-diffusion.cpp's DGL scripts load the models once and draw a whole batch (`make_dgl.py`), which matters
  with the laptop's 86 MB/s HDD (6.5 GB of weights is ~75 s to read).

Files (`~/1060/models/zimage`, sha256 in `run_i2t2i.sh`): `leejet/Z-Image-Turbo-GGUF` z_image_turbo-Q4_0.gguf
(3.68 GB), `unsloth/Qwen3-4B-Instruct-2507-GGUF` Q4_K_M (2.50 GB), `Comfy-Org/z_image_turbo` ae.safetensors
(0.34 GB). Next candidate for real edits: FLUX.2 klein 4B (reference-image editing, also in sd.cpp).

## Building for Pascal

`setup_sd.sh`: pinned commit, CUDA 12.0 (`/usr/lib/nvidia-cuda-toolkit/bin/nvcc`) + g++-12, sm_61, CUTLASS off
(its INT8 GEMM and CuTe attention need Turing or newer). CUDA 12.0 declares `__float22bfloat162_rn` only for
sm_80+, so `patches/pascal_cuda12_0.py` replaces the one use with per-element conversions.

## Test photos: Unsplash Lite

`fetch_unsplash.py` picks N photos from the Unsplash Lite dataset (25k photos, 1.2.0): the photo list comes
from a Hugging Face mirror (pinned revision, sha256), the photos from images.unsplash.com at 768 px wide. Each
photo comes with Unsplash's own description and an AI caption, kept in the manifest.

Licence (dataset TERMS.md): the Lite dataset may be downloaded, stored and used internally, also commercially,
but its photos must not be disclosed, published or redistributed. So the photos stay in `~/i2t2i-data` on the
laptop, outside the checkout, and are never committed, uploaded to Kaggle or put in a PR. The contact sheet is
a local file. Our own generated images and texts are not covered by that rule, but they are close copies of
the photos (especially `i2i`), so they stay local too unless Reuben decides otherwise.

## Running

```bash
cd experiments/i2t2i
FETCH=1 ./run_i2t2i.sh          # first run: downloads 6.5 GB of models, builds sd-cli (~20-30 min)
N=32 ./run_i2t2i.sh             # more photos
```

Env: N (8), SEED, AREA (512: about 512x512 pixels, photo aspect kept), STEPS (8), I2I (0.6), EDIT (0.95),
CTX (16384). If the batch runs out of VRAM, the missing images are retried once with VAE tiling.

## Cloud checks (2026-12-18, 4 CPU cores, no GPU)

- `sd-cli -M dgl` with `make_dgl.py`'s batch script: text-to-image and img2img both work on the CPU build
  (256x256, 4 steps: ~58 s per step under load). Peak RAM with every component on the CPU: 6.5 GB.
- The CUDA build (`setup_sd.sh` settings) with CUDA 12.0.140 + g++-12, the laptop's toolchain: compiles and
  links after the one bf16 patch; `sd-cli --version` and `--check` of the batch script run (no GPU to run it on).
- Full dry run, 2 test photos at 256 px, 4 steps: captions -> 6 images (t2i, i2i, edit) -> judge -> report and
  contact sheet all work. Z-Image's pictures are good; the "winter" edit turned blossom into snowy branches.

## Expected laptop timings (estimates, not measured)

DiT ~6B parameters x ~1.2K tokens per step at 512x512 is ~14 TFLOP per step; at an effective 2-3 TFLOP/s on the
1060 that is ~5-7 s per step, so ~45-55 s per caption-only image (8 steps) and ~1.5-2 min per photo for all three
images (8 + 4 + 6 steps). N=8: ~15 min of drawing, plus ~2 min of captions, ~4 min of judging and ~3 min of model
loading. The first run adds the 6.5 GB download and the sd-cli build (~20-30 min at -j4).
- The 9B side was dry-run against stock llama-server with SmolVLM-500M as a stand-in (same OpenAI API):
  `vlm_client.py describe` and `judge` (two images in one chat) work end to end.
