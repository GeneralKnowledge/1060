# A no-CUDA LLM engine for the GTX 1060

This engine runs 9B and 27B language models on a six-year-old laptop GPU (GTX 1060 Max-Q, 6 GB) without CUDA.
It talks to the NVIDIA kernel driver directly through `/dev/nvidia*` ioctls, loads precompiled kernels, and
builds its own command buffers. No libcuda, no CUDA runtime, no CUDA toolkit to build.

On the same laptop and the same model files it is **about 2x llama.cpp for one conversation, and serves 8 to 16
conversations at once at 178 to 221 tok/s in total.** It also fits the 27B model entirely in 6 GB of VRAM, where
llama.cpp has to leave part of it on the CPU.

The driver approach comes from [llm.asm](https://github.com/alesha-pro/llm.asm) (MIT), whose hand-written engine
targets Ampere and Ada. This repo ports that path back to Pascal, and adds an engine for PrismML's ternary
[Bonsai](https://huggingface.co/prism-ml) models (Qwen3.5 architecture), a server, multi-agent decoding and an
autotuner. See [NOTICE](NOTICE) for credits.

## Headline numbers

GTX 1060 Max-Q 6 GB laptop, driver 550, 130 W charger. Greedy decoding. Every number below was measured. Each row
names its source in [docs/results.md](docs/results.md), which also gives the run directory and commit.

**One conversation, Bonsai-2-9B (Q2_0, 2.6 GB)**

| | tok/s | vs llama.cpp |
|---|---:|---:|
| llama.cpp CUDA, stock (`llama-server`, same file) | 27.5 | 1.0x |
| PrismML's llama.cpp fork (`llama-server -fa 1`), measured from the client | 31.5 | 1.15x |
| **This engine, one token per step** | **58.4** | **2.1x** |
| **This engine + MTP speculative decoding** (the model's own draft layer, 1 draft) | **79.7** | **2.9x** |
| Same, measured from the HTTP client as a server, vs the fork's own MTP setup (67.7) | 77.9 | 2.5x vs fork plain |

Output with MTP is token-for-token identical to one token per step. An English-only option that scores only the
first 32K vocabulary ids when drafting reaches 92.6 tok/s, but it slows French and Chinese text down, so it is not
a default ([docs/negatives.md](docs/negatives.md)).

**Bonsai-2-27B (PTQ1_0, 1.75 bits per weight) fully on the 6 GB GPU**

| | decode tok/s | time to first token, ~3K prompt |
|---|---:|---:|
| PrismML fork, 62 of 64 layers on the GPU, rest on the CPU | 8.9 | 73.4 s |
| **This engine, every layer on the GPU** (6050 of 6144 MiB used) | **17.8** | **44.8 s** |

**Many conversations at once (9B, one copy of the weights)**

| | total tok/s | per conversation |
|---|---:|---:|
| PrismML fork, 4 parallel slots (`-np 4`) | 64.9 | 16.3 |
| This engine, 4 agents | 111.6 | 27.9 |
| **This engine, interactive mode: 8 agents x 8.7K context each** | **177.8** | 22.2 |
| **This engine, batch mode: 16 agents x 16K context (paged K/V)** | **221.1** | ~13.8 |

The fork's parallel mode was measured at 4 slots only; an 8 or 16 slot fork run is still to do.

**Long prompts.** At ~4K tokens of depth the engine reads prompts at 309 tok/s, against 293 tok/s for the fork's
512-token batches. At 30K tokens the fork with flash attention is still faster (131.6 s against 148.5 s to the
first token). Contexts up to 64K are validated on the 6 GB card.

**Other GPUs.** The same engine on a Kaggle Tesla T4 (Turing), with a Turing driver layer: Bonsai-9B 82.8 tok/s
against llama.cpp's 49.4, the 27B (Q2_0) 26.8 against 16.7. On the T4, llama.cpp's tensor-core prompt processing is
still 2.8x faster than ours at 30K tokens.

**Quality.** Every speedup is checked against a reference path, and differences are counted as exact, near-tie (the
top two candidates within 0.1 nats) or genuine. The server engine's checks: 23 exact, 4 near-tie, 0 genuine
([docs/correctness.md](docs/correctness.md)). Bonsai-9B on this engine against stock Qwen3.5-9B (Q4_K_M) on stock llama.cpp: 46 vs 47 of 50 GSM8K problems, 9 vs 9
code tasks that both finished, at 3.0x the speed (56.2 vs 18.6 tok/s), 4.2x with MTP.

## What makes it fast

- **The whole token is one command buffer.** All ~320 kernel launches of a token are prebuilt once; per-token values
  (token id, position) live in GPU memory. The CPU only rings a doorbell and waits on a semaphore.
- **Kernels shaped for 2-bit weights on Pascal.** Ternary weights stay as 2-bit codes that feed the `dp4a` int8 dot
  product with one shift and one mask; activations are permuted to match. Several output rows per warp keep the
  activations in registers: 132-170 GB/s on the matrix-vector products, 76% of the card's bandwidth over a whole token.
- **The model's own MTP layer drafts tokens,** the trunk verifies 2-3 columns per weight read, and rejected drafts are
  discarded through ring slots for the recurrent (DeltaNet) state, with no copies.
- **Batched prompt passes** (16 tokens per weight read) with tiled attention.
- **Agents share one copy of the weights** and are decoded together as a small GEMM; K/V is either per agent or a
  paged pool.
- **The 27B fits** because the ternary weights are repacked at load (1.75 bits per weight), the embedding stays in
  host RAM, and the recurrent state is updated in place.
- **An autotuner** picks context size, draft count and kernel variants per GPU, driver and model, and only accepts a
  setting whose output matches the defaults.

[docs/how-it-works.md](docs/how-it-works.md) explains each part, and [docs/techniques.md](docs/techniques.md) lists
every technique with its measured effect, whether it keeps output identical, whether it carries over to newer
GPUs, and the closest prior work.

## Quick start

You need Linux, an NVIDIA GPU of the Pascal generation (GTX 10xx; sm_61 for `dp4a`), the proprietary driver 550.x,
gcc and Python 3. Nothing else.

```bash
make                                   # builds the engine binaries (seconds; no CUDA toolkit)
make selftest                          # CPU-only server checks with a fake engine

# models (Apache-2.0, from PrismML on Hugging Face): see docs/models.md
python3 engine/bonsai/serve.py --model Ternary-Bonsai-2-9B-Q2_0.gguf \
        --mtp Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf --port 8099
curl -s http://127.0.0.1:8099/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hello"}]}'
```

It is an OpenAI-style server: chat completions with streaming, sampling, stop strings, JSON-schema output and
thinking on/off. `--agents N`, or `--mode interactive` / `--mode throughput` after autotuning, serves several conversations at once. See
[server/README.md](server/README.md). Run the autotuner once per machine for the best settings
(`engine/bonsai/run_autotune.sh`, ~15 min).

Other drivers or GPU generations will refuse to start: the ioctl structures and launch descriptors differ per
generation ([docs/gpu-generations.md](docs/gpu-generations.md)).

## Layout

| Path | What |
|---|---|
| `engine/pascal/` | The driver layer (`nvp.h`: device, memory, cubin loading, launches, command buffers), the first probe, and a Qwen3-0.6B engine |
| `engine/bonsai/` | Bonsai 9B / 27B engines (`bonsai_pascal.c` one-shot, `bonsai_serve.c` server engine), kernels and their cubin, the HTTP server, autotuner, checks and benchmark scripts. One runnable directory: the scripts expect each other here |
| `engine/turing/` | The Turing (T4) twin of the driver layer, and its probes |
| `engine/cpu/` | llm.asm's CPU engine vs llama.cpp on the CPU (side check) |
| `server/` | How to run and configure the server |
| `bench/` | How to reproduce every headline number, and result summaries |
| `docs/` | How it works, the techniques list, results with sources, correctness, negative results, porting notes, GPU generations |

## Status and limits

- A research engine, measured on one laptop. Pascal + driver 550 is the tested path; Turing runs on Kaggle T4s.
- Models: Bonsai-2 (Qwen3.5 hybrid DeltaNet/attention) 9B in Q2_0 and 27B in PTQ1_0 or Q2_0; Qwen3-0.6B in Q8_0.
- One default is lossy by choice: prompt activations are scaled per 64 values instead of per 32 for the 9B. A
  20-question reading test on a 29K-token story gave identical answers either way ([docs/correctness.md](docs/correctness.md)).
- Weak spots are listed in [docs/negatives.md](docs/negatives.md): very long prompts, parallel prompt reading in agent
  mode, and anything that needs tensor cores.

## License

MIT, see [LICENSE](LICENSE). Model weights are not included; Bonsai models are Apache-2.0 by PrismML.
