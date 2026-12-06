# Related work: what each project actually does, and what we take

Checked on 2026-12-05 against each project's own README/docs (repos cloned at the commits noted) or
paper. "Bonsai" = Ternary-Bonsai-2 4B/9B/27B, which are **dense** Qwen3.5/3.8 models: there are no
experts, so expert caching applies to them only as "which layers/tensors live where".

| Project | What it really is | Runs on the 1060? | Take | Leave |
|---|---|---|---|---|
| **Strata** (crl33/strata = Niko1221/Strata, 7dd5cf1, MIT) | Engine for one big MoE (Qwen3.8-Flash-Next 125B, DeepSeek V4.1-Flash). Hot experts in VRAM, all experts in RAM, a 29 GB lookup table on SSD; drafter for speculation | No in practice: needs >= 32 GB RAM+VRAM (we have ~13.6). GTX 10 / sm_61 is an experimental CUDA 12 path | (1) Missed experts split between PCIe copy and CPU compute, share = `L / (L + 1.85 R)` from measured link speed L and CPU expert speed R, refined during decode. (2) Prefill CPU share: time both sides per layer, give the CPU the share where both finish together, and keep timing with/without so it switches off when slower (it was slower on one ROCm box). This is the exact "measure, then decide" rule we want | The runtime |
| **Project Maya** (mw00/project-maya, MIT) | Self-hosted server for GLM-5.3-Flash and DeepSeek-V4.1-Flash, bundles Strata + ggml + exllamav3 | No: compute capability >= 7.0, "Pascal experimental, not validated", 32 GB RAM | `--calibrate` (10-15 min) measures GPUs/CPU/RAM/SSD and decides placement and whether the drafter is kept: a model for our stage 5 auto-tuning | Everything else (MoE-specific) |
| **Colibri** (JustVugg/colibri, 2a89b1d, Apache-2.0) | Pure-C engines per model family; GGUF import; CPU, CUDA, Vulkan, Metal; experts tiered VRAM/RAM/SSD by measured routing heat | CPU path yes. CUDA chain for qwen36 not confirmed for sm_61 (one engine has a pre-Ampere build flag). No Vulkan on the laptop. Refuses PTQ1_0 and PQ2_0 (Prism's own types); takes Q2_0 | Its Bonsai numbers are on a **Ryzen 7 PRO 8700GE, 8 cores, DDR5** (4B 34.8-39.2, 9B 21.6-23.3, 27B 6.8-7.5 tok/s CPU; RTX PRO 4000 CUDA 4B 176-183, 9B 101-105). Also: Ternary-Bonsai-2.5-27B exists with an MTP head (7.9 GB Q2_0-mtp): 3 drafts gave 1.5-2x | CPU-only decode (user decision: GPU-first). Its CPU figures are not targets for this laptop (DDR5 vs DDR4-2666) |
| **AirLLM** (lyogavin/AirLLM, Apache-2.0) | PyTorch/transformers; splits the model into per-layer files and loads one layer at a time with prefetch | Probably, but slow by design: every token streams all layers from disk | Layer staging and overlap of load with compute, for prefill/verify only | Disk in the decode loop; PyTorch runtime |
| **FreeToken** (FlashML-org/FreeToken, Apache-2.0) | Python + Triton MoE server; bandwidth-adaptive CPU/GPU co-execution (q* policy), double-buffered full-layer prefill streaming, global LRU expert cache, runtime VRAM re-split between experts and KV | No: RTX 30/40/50 listed; its setup builds sm_75+ only with CUDA 13 (no Pascal) | The policy ideas: split by measured bandwidth; double-buffered layer streaming for prefill; move VRAM between weights and KV at runtime | The runtime |
| **PowerInfer** (Tiiny-AI/PowerInfer) | ggml-based; hot neurons on GPU, cold on CPU, predicted by per-model predictors | No for Bonsai: only ReLU/ReGLU/squared-ReLU models (Falcon, ReLU Llama 2, ProSparse, Bamboo); predictor training code unreleased | Activation locality is worth a quick check on Bonsai's FFN (SwiGLU, so probably weak) | Its model formats |
| **MoE-Infinity** (paper 2401.14361) | PyTorch; batch-1 MoE serving with expert activation traces matched to the current request to drive prefetch and eviction | MoE only; tested on 24 GB A5000 with 32 GB-1 TB host RAM | Trace-driven prefetch/eviction, if we ever add an MoE model | |
| **FlexGen** (ICML 2023) | Throughput engine: large batches, weights/KV/activations scheduled across GPU/CPU/disk with a linear-programming policy | Throughput mode only; not interactive | The cost-model approach to placement | Its batch-heavy setting |
| **llama.cpp / ggml** | The control. Mature CPU kernels, mmap, `-ngl`/`-ot` placement, op offload of large batches to the GPU | Yes (pinned build and PrismML fork already on the laptop) | Baseline for every number; its op-offload of prefill layers is the existing form of option 3 | |

## What follows for this laptop

- Every MoE expert-caching system assumes 24-32+ GB of host RAM. With 7.6 GiB they are out of reach
  whatever the GPU, which is the main argument for a RAM upgrade *if* we want to run MoE models; for
  the dense Bonsai models on a GPU-first engine, capacity is not the bottleneck (the 27B already fits in
  RAM). Whether more RAM **bandwidth** (a second DIMM, if the slot is empty) matters depends on how many
  layers stay on the CPU; stage 0 measures the bandwidth and infers the channel count.
- The mechanisms that transfer to dense models are: measured CPU-vs-PCIe split for weights that live in
  RAM, double-buffered layer streaming for prefill/verify, keeping disk out of the decode loop, and
  self-calibration at load.
