# llm.asm on the GTX 1060 laptop

[llm.asm](https://github.com/alesha-pro/llm.asm) (MIT) is hand-written x86-64 NASM.
Only its Phase 1 CPU engine (`build/asm-llm`, Qwen3 dense, Q8_0/Q4_0/Q4_K, AVX2+FMA+F16C)
runs on this laptop: the GPU engines are hand-assembled SM86/SM89 SASS (Ampere/Ada) that
talk to `/dev/nvidia*` directly, and the Qwen3.5 (DeltaNet) path exists only in the
bare-metal OS kernel.

- `gguf2asmbin.py` exports a Qwen3 dense GGUF to `.asmbin` with llm.asm's own exporter,
  copying Q8_0 blocks bit-exactly, so both engines run the very same weights.
- `bench.py` runs asm-llm and llama-bench on the CPU only, pp and tg separately,
  interleaved A/B per repeat, and writes JSON.

```bash
python3 experiments/llmasm/gguf2asmbin.py ~/llmasm models/Qwen3-0.6B-Q8_0.gguf models/qwen3-0.6b-hf \
    models/qwen3-0.6b-q8_0.asmbin
python3 experiments/llmasm/bench.py --asm ~/llmasm/build/asm-llm --asmbin models/qwen3-0.6b-q8_0.asmbin \
    --llama-bench <llama-bench> --gguf models/Qwen3-0.6B-Q8_0.gguf --threads 1,6,12 --out results.json
```
