# Image input for Bonsai-9B (no-CUDA engine + serve.py)

Prism's vision projector, `Ternary-Bonsai-2-9B-mmproj-Q8_0.gguf` (0.62 GB, sha256 `e0cb6f69…53db`), on our engine.
It is the same file the Ollama `bonsai-2.5:9b` listing pairs with Bonsai 2 9B Q2_0.

## What the mmproj is

`clip` / `qwen3vl_merger`: a 27-block ViT (width 1152, patch 16, 2x2 spatial merge) and a 2-layer merger to
4096, the 9B's width. It has no deepstack layers, so the image only enters at the input: each merged patch is
one "token" whose embedding replaces a token embedding. The LLM side needs one more thing: Qwen3.5's
**interleaved M-RoPE** (`qwen35.rope.dimension_sections = [11, 11, 10, 0]`, llama.cpp `LLAMA_ROPE_TYPE_IMROPE`).
Rotary pair i takes the time position when i % 3 == 0, the row when i % 3 == 1 and the column when i % 3 == 2.
Text tokens have all three equal, which is ordinary rope. An image at position p0 with an nx x ny grid gives
token k the positions (p0, p0 + k / nx, p0 + k % nx), and the next position is p0 + max(nx, ny) (mtmd's
`MTMD_POS_TYPE_MROPE`). Image tokens attend causally, like text.

## How it runs

```
serve.py --mmproj M.gguf ── image_url (data: URL) ──> mmproj_embed (CPU, libmtmd) ──> rows file (n x 4096 f32)
          │                                                         │
          └── SEQ with ids IMG_BASE + row ── IMG row n nx ny file ──┴──> bonsai_serve image pool (VRAM)
```

- **Encoder** (`mmproj_embed.cpp`, built by `build_embed.sh` against a pinned llama.cpp, CPU by default): a
  persistent process, `ENC image out` -> `OK n nx ny n_pos ms pre post`. It opens the text model mmapped and
  never runs it (mtmd needs its hparams and vocab).
- **Engine** (`bonsai_serve`, opt-in with `BONSAI_IMG_ROWS=N`): an image pool of N rows of D floats, the
  `IMG` command that fills rows from a file, and `vis` (device array: per slot, the M-RoPE position and the image
  row). `k_embed_img_cols` overwrites the embedding of image slots after the token embedding, and
  `k_qk_rope_cols_[h]v` is `k_qk_rope_cols_[h]` with each pair's position taken from `vis` while the sequence
  holds an image. These are new kernels (`vision_kernels.cuh`). The 310 existing kernels are byte-identical in
  the rebuilt cubin. Without `BONSAI_IMG_ROWS` the segments are the text engine's, unchanged. With it, a
  text-only sequence uses vis[0] = 0, which is the same arithmetic (run_vision.sh step 3 checks this).
- **Server** (`serve.py --mmproj`): image parts become `{"type": "image"}` for the chat template, which renders
  `<|vision_start|><|image_pad|><|vision_end|>`. The pad is replaced by the image's pool rows. Images are
  encoded once per server (sha256), and the pool is a bump allocator that starts over at row 0 when full. The
  engine drops caches that held rewritten rows. Prompt reuse works across turns, because image ids are distinct
  per row. On the photo from llama.cpp's tests, the prompt is 321 tokens, the same as llama-server.
- Off in throughput mode (`--agents`), with quantized K/V (`BONSAI_KV=8|4|3`), the 27B one-slot state and
  LV mode: the engine refuses at start-up.

## VRAM (6 GB GTX 1060)

| part | VRAM |
|---|---|
| engine, 9B Q2_0 + MTP, ctx 32K, fp16 K/V (measured 2026-12-06) | ~4.53 GB |
| image pool, `--img-rows 4096` (default) | 64 MB |
| vis array, ctx 32K | 0.5 MB |
| encoder on the CPU (default) | 0 |
| encoder on the GPU (`--vision-gpu`, CUDA build) | est. 1.0-1.5 GB: mmproj 0.62 + CUDA context + buffers; fits only with ctx <= 16K |

## Cloud checks (2026-12-15, no GPU)

- Stock llama.cpp 08c00f2 on the CPU with Q2_0 + mmproj-Q8_0 answers the 5 test-image questions right
  (red square on blue, 3 circles, vertical stripes, "second", 1969): `cpu_reference_image.jsonl`.
- `serve_selftest/run.sh` with `VISION=1`: 15/15 image checks (layout, two images, an image in an earlier turn,
  stream, pool wrap-around + re-upload, errors), and the existing text checks are unchanged.
- serve.py with the real tokenizer, template and encoder (fake engine): prompt token counts are the same as
  llama-server's for every image chat (321, 176, 173, 173, 326, 322).
- Encoder: the 640x488 photo -> 300 tokens (20 x 15), 4.1-4.6 s on 4 cloud cores.

## Laptop run

`run_vision.sh` (FETCH=1 downloads the mmproj; the first run builds the encoder, ~10 min). It checks text
identity (image input off vs on), runs the image chats, runs the same chats on llama-server with the same mmproj
as a reference, and records GPU memory.
