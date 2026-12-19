#!/usr/bin/env python3
"""Write one stable-diffusion.cpp DGL script that draws every job of a batch with Z-Image-Turbo, loading the
models once (sd-cli -M dgl --script batch.dgl).

    make_dgl.py JOBS.jsonl OUT.dgl --dit D.gguf --llm Q.gguf --vae ae.safetensors [--steps 8] [--text-cpu]

JOBS.jsonl: one job per line: {"out": PNG path, "prompt": text, "width": W, "height": H, "seed": S,
"init": JPG path or "", "strength": 0-1}. A job with "init" is img2img: the photo is resized to W x H, encoded
by the VAE, noised to the step that "strength" picks (strength 1 = from pure noise) and sampled from there.

--text-cpu runs the text encoder (Qwen3-4B) on the CPU and keeps the DiT + VAE on the GPU, so the three fit in
6 GB without moving weights per step. Without it all three go to the default backend.
"""
import argparse
import json


def q(s):
    return json.dumps(s)   # a JSON string literal is a valid DGL string literal (\" \\ \n escapes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("out")
    ap.add_argument("--dit", required=True)
    ap.add_argument("--llm", required=True)
    ap.add_argument("--vae", required=True)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--text-cpu", action="store_true")
    ap.add_argument("--rng", default="cuda")
    ap.add_argument("--vae-tiling", action="store_true", help="decode/encode in 32x32-latent tiles (less VRAM, retry path)")
    ap.add_argument("--skip-done", action="store_true", help="leave out jobs whose output already exists")
    a = ap.parse_args()
    jobs = [json.loads(line) for line in open(a.jobs) if line.strip()]
    if a.skip_done:
        import os
        jobs = [j for j in jobs if not os.path.exists(j["out"])]
    tile = ", tiling = tiling(tile_size_w = 32, tile_size_h = 32)" if a.vae_tiling else ""
    col = lambda k, f=q: "[" + ", ".join(f(j[k]) for j in jobs) + "]"   # noqa: E731
    text_backend = ', backend = "cpu"' if a.text_cpu else ""
    src = f"""# version: 0.0.0
# written by experiments/i2t2i/make_dgl.py: {len(jobs)} jobs, Z-Image-Turbo, models loaded once

var {{
    dit_path = {q(a.dit)}
    text_path = {q(a.llm)}
    vae_path = {q(a.vae)}
    steps = {a.steps}
    rng_type = {q(a.rng)}
    outs = {col("out")}
    prompts = {col("prompt")}
    inits = {col("init")}
    t2i_jobs = [{", ".join(str(k) for k, j in enumerate(jobs) if not j["init"])}]
    i2i_jobs = [{", ".join(str(k) for k, j in enumerate(jobs) if j["init"])}]
    strengths = {col("strength", lambda v: repr(float(v)))}
    widths = {col("width", str)}
    heights = {col("height", str)}
    seeds = {col("seed", str)}
}}

fn load_init(path, width, height) {{
    pixels = image::to_f32(image::load(path), channels = 3)
    return tensor::interpolate(pixels, size = tensor::vector([width, height], dtype = "i64"), mode = "bilinear")
}}

fn finish(i, predict, base, sigmas, rng, vae, outs) {{
    start = add_noise(predict, base, tensor::randn_like(base, rng = rng), sigma = sigmas[0])
    latent = sample(start, sigmas, predict = predict, method = "euler", rng = rng)
    return image::save(outs[i], vae_decode(vae, dit_to_vae_latents(vae, latent){tile}))
}}

fn draw_t2i(i, model, text, vae, steps, rng_type, outs, prompts, widths, heights, seeds) {{
    rng = make_rng(rng_type, seed = seeds[i])
    predict = predictor(model, encode_prompt(text, prompts[i], width = widths[i], height = heights[i]))
    base = tensor::zeros(latent_shape(vae, width = widths[i], height = heights[i]))
    sigmas = make_sigmas(predict, latent = base, steps = steps, scheduler = "discrete")
    return finish(i, predict, base, sigmas, rng, vae, outs)
}}

fn draw_i2i(i, model, text, vae, steps, rng_type, outs, prompts, widths, heights, seeds, inits, strengths) {{
    rng = make_rng(rng_type, seed = seeds[i])
    predict = predictor(model, encode_prompt(text, prompts[i], width = widths[i], height = heights[i]))
    base = vae_to_dit_latents(vae, vae_encode(vae, load_init(inits[i], widths[i], heights[i]), rng = rng{tile}))
    sigmas = make_sigmas(predict, latent = base, steps = steps, scheduler = "discrete")
    skip = steps - math::floor(steps * strengths[i])
    return finish(i, predict, base, sigmas[skip:], rng, vae, outs)
}}

fn main() {{
    model = load_dit(dit_path, family = "z_image")
    text = load_text_encoder(text_path, family = "z_image"{text_backend})
    vae = load_vae(vae_path, family = "z_image")
    a = map(t2i_jobs, process = draw_t2i, model = model, text = text, vae = vae, steps = steps, rng_type = rng_type,
            outs = outs, prompts = prompts, widths = widths, heights = heights, seeds = seeds)
    b = map(i2i_jobs, process = draw_i2i, model = model, text = text, vae = vae, steps = steps, rng_type = rng_type,
            outs = outs, prompts = prompts, widths = widths, heights = heights, seeds = seeds, inits = inits, strengths = strengths)
    return {{t2i = a, i2i = b}}
}}
"""
    open(a.out, "w").write(src)
    print(f"{a.out}: {len(jobs)} jobs")


if __name__ == "__main__":
    main()
