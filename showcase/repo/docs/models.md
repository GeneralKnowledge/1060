# Models

No weights are in this repo. All models below are on Hugging Face; Bonsai is Apache-2.0 by PrismML.

| Model | File | Size | Used by |
|---|---|---:|---|
| Bonsai-2-9B trunk | [prism-ml/Ternary-Bonsai-2-9B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-9B-gguf) `Ternary-Bonsai-2-9B-Q2_0.gguf` | 2.6 GB | `serve.py --model`, `bonsai_pascal` |
| Bonsai-2-9B MTP draft layer | same repo, `Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf` (only its MTP layer is read) | | `serve.py --mtp`, `BONSAI_MTP=` |
| Bonsai-2-27B | [prism-ml/Ternary-Bonsai-2-27B-gguf](https://huggingface.co/prism-ml/Ternary-Bonsai-2-27B-gguf) `Ternary-Bonsai-2-27B-PTQ1_0.gguf` | ~5.9 GB | `serve.py --model` (fits a 6 GB card) |
| Bonsai-2-27B, Q2_0 | same repo, `Ternary-Bonsai-2-27B-Q2_0.gguf` | | 16 GB cards (T4); token-by-token prompts |
| Qwen3-0.6B | [Qwen/Qwen3-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF) `Qwen3-0.6B-Q8_0.gguf` | 0.6 GB | `engine/pascal/qwen3_pascal` |

```bash
pip install -U huggingface_hub
hf download prism-ml/Ternary-Bonsai-2-9B-gguf Ternary-Bonsai-2-9B-Q2_0.gguf Ternary-Bonsai-2-9B-PQ2_0-MTP-Q8_0.gguf --local-dir models
hf download prism-ml/Ternary-Bonsai-2-27B-gguf Ternary-Bonsai-2-27B-PTQ1_0.gguf --local-dir models
```

The engine reads the `prism.hadamard` metadata (version 1 or 2, tied output, grouped V) from the file. Other Qwen3.5-architecture GGUFs in Q2_0 / PTQ1_0 may work but were not tested.

The 27B has no MTP layer of its own; the lab grafted Qwen3.5-27B's MTP layer onto it (`engine/bonsai/mtp27/`).
That path is opt-in and limits the context to ~1.5K tokens on a 6 GB card.

The benchmark scripts default to the lab's paths (`$HOME/1060/models/...`); set `MODEL=` and `MTP=` (and `FORK=` for
the llama.cpp comparison builds) when you run them.
