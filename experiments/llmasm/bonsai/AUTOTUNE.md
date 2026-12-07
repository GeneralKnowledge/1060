# Autotune: the most out of this GPU for this model

`autotune.py` finds the best lossless settings of the server engine (`bonsai_serve`) for one GPU, driver and
model, and writes a profile that `serve.py` loads at start. Run it once per machine and again whenever the GPU,
driver, model file or engine changes (serve.py says when the engine has moved on since the profile was made).

```bash
./run_autotune.sh                 # quick: ~15 min for Bonsai-9B (2 rounds, fewer candidates)
QUICK=0 ./run_autotune.sh         # full search: ~45-60 min
EXTRA="--knobs NVP_WAIT_US,BONSAI_PREFILL" ./run_autotune.sh   # only some knobs
python3 autotune.py --model M.gguf --mtp MTP.gguf --dry         # print the plan, run nothing
```

## What it does

1. **Machine**: GPU name, driver, VRAM (nvidia-smi) and a content id of the model and MTP files give the
   profile key (`tune_key.py`): `<gpu>_drv<driver>_<model>_<id>_mtp<id>`.
2. **Fit**: the largest context that fits. The engine's own cap (from its max_ctx check: 4095 x 256 since 6e2c6fc, the attention grid bound), VRAM measured
   with nvidia-smi at two context sizes (fixed cost + cost per token, so fp16 KV, checkpoints and MTP are all
   counted as the engine really allocates them), minus what other programs hold and `--reserve-mib` (256).
   Then a start at that size and a long-prompt fill (whole context; 4K in quick mode) must succeed.
3. **Baseline**: the engine defaults at that context. Reference ids for four chat prompts (English, Python,
   French, Chinese) and a long prompt, decode tok/s per language and prompt tok/s.
4. **Tune**, one knob at a time (coordinate descent). For each knob, every round starts a fresh engine for the
   incumbent and each candidate in alternating order (interleaved A/B, like `hetero/stage1/run_ab.sh`). A
   candidate wins on the median of per-round paired gains, only if it is faster in every round (2 rounds) or
   most rounds (3+) by at least `--min-gain` (1%), with no language slower by more than 2%, and for knobs that
   touch both decode and prefill, neither getting worse by more than 1%.
   **Output gate** (user rule 2026-12-06): ids must equal the reference ids on every prompt, or split only at a
   near-tie (`serve_check.tie_report`: both top-2 gaps < 0.1, logits within 0.1, picks in each other's top 2),
   probed by restarting both settings at the split. Hotter than `--max-temp` (87 C)? It waits to cool first.
5. **Confirm**: defaults vs the tuned set, interleaved, both workloads; draft acceptance and GPU ms per pass.
6. **Speed at depth**: decode tok/s after 0, 8K, 32K and (full mode) almost the whole context is already used,
   in one engine process. The fill also proves attention runs at that depth. This is what a long conversation costs.
7. **Throughput mode** (only when the engine has `BONSAI_AGENTS`, the multi-agent branch): VRAM model from three
   starts (shared + per agent + per agent-token), the context each agent gets at 1-4 agents, then interleaved
   rounds of every agent count with all agents generating at once. Each agent's ids must equal its prompt run
   alone (agents are exact by design, so no near-tie allowance). Recommends the agent count with the highest total
   tok/s whose agents still get `--min-agent-ctx` (8192) tokens each.
8. **Profile**: `~/.local/share/bonsai/profiles/<key>.json` (one per machine, shared by every checkout;
   `BONSAI_PROFILE_DIR` overrides), plus `autotune_runs/<time>/` with `report.md`, `trials.jsonl` (every run),
   `autotune.log`, `engine.log`, `profile.json`.

`serve.py --profile auto` (default) applies the profile's context and settings; `--ctx`, `--nd` and any
`BONSAI_*`/`NVP_*` variable already set win over it; `--profile off` ignores it; `--profile PATH` uses a file.

## Knobs

At start the tuner scans `bonsai_serve.c` and every header it includes for `BONSAI_*`/`NVP_*` variables. Each one
must be either in its `KNOBS` table (searched) or in `NOT_TUNED` (with the reason: debug, lossy, memory, the
throughput stage...). Anything else is printed as **NEW KNOB** in the log and the report, so an engine feature
cannot be silently left out of tuning again. Knobs the engine in this checkout does not read are skipped.

| knob | default | tried | decides on |
|---|---|---|---|
| context (`max_ctx`) | 32768 | largest that fits | fit step |
| `NVP_WAIT_US` host wait | 50 | 0, 20, 100 | decode + prefill |
| `BONSAI_ND` MTP drafts | 2 | 1, off | decode |
| `BONSAI_PREFILL` tokens per prompt pass | 16 | 8, 0 | prefill |
| `BONSAI_PF_WR` GEMM row groups | 4 | 1, 2 | prefill |
| `BONSAI_PF_PREP_G` prep CTAs | 1 | 0, 2, 4 | prefill |
| `BONSAI_PREP2` (prefill builder only) | 8 | 0 | prefill |
| `BONSAI_PF_PREP`, `BONSAI_PF_DELTA` kernel versions | 3, 4 | 2; 2, 1, 3 | prefill |
| `BONSAI_MTP_PICK` draft head on the picked column | 1 | 0 | decode (full mode) |
| `BONSAI_SV_PREP`, `BONSAI_FUSE_DELTA`, `BONSAI_SV_ATT` decode kernels | 3, 1, 2 | 1, 0, 1 | decode (full mode) |
| `BONSAI_SV_GEMV` half-block mat-vecs | off | hb | decode (full mode) |
| `BONSAI_PF_ATT` prefill attention | 3 | 2, 1 | prefill (full mode) |
| `NVP_L1` L1 caching | 1 | 0 | decode + prefill |
| `BONSAI_AGENTS` x `BONSAI_AGENT_CTX` | - | 1-4 agents, context that fits | total tok/s (throughput stage) |
| `BONSAI_DRAFT_VOCAB` | off | 32768, 65536 | **opt-in only** (`--knobs`) |

Not tuned, on purpose:
- Lossy toggles (`BONSAI_SKIP_LAYERS`, `BONSAI_HEAD_VOCAB`, coarser activation scales) are never tried.
- `BONSAI_DRAFT_VOCAB` is lossless but cuts draft acceptance on French (32%) and Chinese (16%); the user's
  review (2026-12-06) says it must not become a default, so the tuner only tries it when named.
- `BONSAI_KV` stays fp16 (validated; 32 doubles KV memory for no speed gain), `BONSAI_NCK` stays 4.
- `BONSAI_PREP2`/`BONSAI_ADD_R` are decode knobs of `bonsai_pascal` only: `bonsai_serve`'s multi-column
  decode (`k_prep_cols`, `k_q2c*`) never reads them.

## Context size is not hardcoded

Since 09vybx 6e2c6fc the engine sizes its prompt/output arrays from max_ctx at start (they used to be fixed at
65 536), so the only limits are VRAM and the attention grid (4095 x 256 = 1 048 320 tokens). The fit picks what
VRAM holds: about 73K tokens for 9B on the 6 GB 1060, several hundred K on a 24 GB card. If the start runs out of
GPU memory anyway, the fit steps the context down 10% and tries again. `--max-ctx N` caps it (for example
`EXTRA="--max-ctx 65536"`). Contexts above 65K are new for the attention kernels: full mode fills the whole
context once; quick mode fills 4K, and the depth curve 32K.

## Other GPUs

Nothing in the tuner is GTX 1060 specific: candidates are the engine's env knobs, the fit is measured, and the
key includes the GPU name and driver. On a new card (Kaggle T4, later others) run the same script; for Kaggle it
belongs inside a bundle (one long queued run), not a run of its own.

## Dry run without a GPU

`serve_selftest/fake_engine.py` speaks the engine protocol. `FAKE_FAST=VAR=value` makes that setting 10%
faster, `FAKE_DIFF=VAR=value` makes it change the answer (the gate must reject it):

```bash
T=$(mktemp -d); python3 serve_selftest/make_gguf.py $T/tiny.gguf
printf '#!/bin/bash\nexec python3 %s/serve_selftest/fake_engine.py "$@"\n' "$PWD" > $T/fake; chmod +x $T/fake
FAKE_FAST=NVP_WAIT_US=0 BONSAI_SERVE_EXE=$T/fake BONSAI_PROFILE_DIR=$T/prof python3 autotune.py --model $T/tiny.gguf --mtp $T/tiny.gguf --quick
```

## First result: GTX 1060 Max-Q, driver 550.163.01, Bonsai-2-9B Q2_0 + MTP (2026-12-06, quick, 6.3 min, 0de6845)

- Context: 3241 MiB fixed + 37.0 MiB per 1K tokens (fp16 KV) fits 72 960 tokens; engine cap 65 280 -> **ctx 65280**.
  A 4096-token fill worked (16.8 s). The whole 65K context was not filled in quick mode.
- **BONSAI_ND=1** (one draft per pass instead of 2): +14.4%, ids identical on every prompt. Rejected: NVP_WAIT_US 0 / 100
  (-0.1 / -0.0%), BONSAI_PREFILL=8 (-23.5%), PF_WR=2 (-0.9%), PF_PREP_G=2 (-0.0%).
- Confirm (interleaved): decode 59.2 -> 67.6 tok/s (en 61.8 -> 70.2, code 66.6 -> 70.2, fr 58.1 -> 68.7, zh 51.4 -> 61.9);
  prefill 270 -> 271 tok/s.

Why one draft wins in the server when the engine bench preferred two (likely, not yet measured): every draft is
a serial MTP-layer pass plus a full-vocabulary head (248K rows, about a tenth of the trunk's weight reads), and a
second draft only pays when the first and the second are both accepted. The bench that chose 2 drafts (bonsai_pascal,
82.2 vs 79.7 tok/s, only +3%) used one English prompt at 90-93% acceptance. The autotuner's chat prompts accept
less, most of all French and Chinese, which gained most from ND=1 (+18%, +20%), and code, which accepts best,
gained least (+5%). So the margin the bench measured disappears on ordinary chats. The report now prints draft acceptance and
GPU ms per pass for both settings, so the next run will show this directly. DRAFT_VOCAB (cheaper draft head) would
shift the balance back toward 2 drafts on English/code, but it hurts French/Chinese and stays opt-in.

## Workload modes (2026-12-07)

One agent count is not right for every workload, so the profile now holds three modes and `serve.py --mode`
picks one (`--agents N` still overrides the count; profiles without `modes` keep working):

| mode | what it optimises | how the tuner picks it |
|---|---|---|
| `single` (default) | one person's response latency | one conversation, MTP drafts, tuned env, fitted context |
| `throughput` | total decode tok/s (batch jobs) | the agent count (1,2,3,4,8,16 where the context fits, `--agent-counts`) with the most total decode tok/s, ids exact vs alone |
| `interactive` | total tok/s without starving conversations | the most total decode among counts where each conversation keeps >= `--min-agent-rate` (12) tok/s, a newcomer with a `min-agent-ctx/2`-token prompt gets its first token within `--max-join-ttft` (8 s), and running conversations never pause more than `--max-freeze` (3 s) while it joins; none -> one conversation at a time |

The join test (per agent count, same engine start): n - 1 agents decode, then one joins with a long prompt;
logged: joiner TTFT, running agents' tok/s in the 3 s before and during the join, longest pause between two
tokens of a running agent. Until chunked prefill lands, a join stalls the others for the whole prompt, so
interactive mode is expected to pick a small count; re-run after chunked prefill.

8 and 16 agents (2026-12-07): above 4 agents the trunk is the GEMM and ids can differ from one agent at top-2 swaps.
`wide_split_probe.py` classified them (16: all near-tie; 8: two just past the 0.1 logit line); the user accepted them,
so `--agent-split-ok 8,16` is the default ('' = exact only). `--modes-only` re-runs just the agent stage and rewrites
the modes of the existing profile (fit, knobs and ctx stay).

Paged K/V in the agent stage (2026-12-07): contiguous K/V gives every agent its full context up front, so 16 agents
fit only ~2.8K each on the 6 GB card and fall under `--min-agent-ctx`. With `BONSAI_AGENT_PAGED=1` the agents share
one pool of 32-position blocks; a request reserves prompt + max_new and waits when the pool is full (16 x 16K ran
exact in run_paged.sh). The stage now also tries `--paged-configs` (default `16:16384,16:8192,8:32768`; '' = none):
each is started once (retried with `BONSAI_AGENT_CKPT=0`, then also `BONSAI_PREFIX_SLOTS=0`, if admission refuses),
then measured in the same interleaved rounds and join test (running agents get 1024 tokens there, since paged K/V
reserves prompt + max_new). Rows record `kv` and `pool_tokens` (shared by all agents: `pool_tokens / agents` each
when every conversation is long). The mode's env carries `BONSAI_AGENT_PAGED=1` (+ any retry setting), so
`serve.py --mode` starts paged. Picks: most total decode; within 2% of it, the most context per agent.

2-4 agents (user decision 2026-12-07 11:05Z): with fused joins (default) the running agents of a 2-4 agent set are
decoded by the 16-column GEMM while a newcomer's prompt is read, so ids can differ from one agent alone
(fusesplit, 256 tokens: top-2 swaps at gaps 0.004-0.074, logit drift 0.073-0.107, the same class as the accepted
8/16 splits). Accepted: `--agent-split-ok 2,3,4,8,16` is the default, provided the BONSAI_AGENT_FUSE=0 control of
run_night part fusesplit is exact (fusion is then the only cause).
