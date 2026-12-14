# Universal Inference Optimisation (UIO)

Optimisations that remove duplicated or wasted work whatever the weight format (thread "Build model-agnostic
inference optimisations", from 2026-12-13).

| File | What |
|---|---|
| [CLASSIFICATION.md](CLASSIFICATION.md) | Existing work in the user's four groups (model-agnostic → quantisation-specific), with evidence levels |
| [SHARED_PREFILL.md](SHARED_PREFILL.md) | Priority 1: shared prefill across agents. Design + the opt-in toggle `BONSAI_AGENT_SPF` (multi_agent.h) |
| `spf_selftest/` | CPU self-test of the shared-prefill planner: the real engine host code with the GPU layer stubbed (`./run.sh`) |
| [qwen3_17b/PLAN.md](qwen3_17b/PLAN.md) | Full-weight control model (Qwen3-1.7B BF16): stages, FP16-R lossless repacking, fit, measurements |
| `qwen3_17b/verify_weights.py` | Proves a GGUF holds the official BF16 weights bit for bit; counts what F16 would change |
| `qwen3_17b/run_stage0.sh` | Stage 0: stock llama.cpp reference on the laptop |
| `run_uio1.sh` | Laptop bundle: `PARTS="spf stage0"` |
| `../llmasm/bonsai/spf_bench.py` | Shared-prefill benchmark (W1 flat, W2 nested, W3 late arrivals, W4 no overlap; ± STA) |
