# C0: on-device coding agent benchmark

Question: can a small low-bit model (Ternary-Bonsai 4B / 9B, Q2_0) work as a Python coding
agent, the kind that would run on an iPhone in ixOS Device Lab: write files, write tests,
run them, fix, and finish?

- `tasks.py`: 8 small build-with-tests tasks in three levels (1 = one function/class,
  2 = a small module with edge cases or sqlite, 3 = several parts, state, two files).
  Each has a hidden acceptance test the agent never sees, and a reference solution.
- `agent_bench.py`: the loop. Each reply is one JSON action
  (`write | read | run | test | done`), forced with llama-server's JSON-schema output.
  Code runs with plain `python3` in a temp folder (10 s per run, 30 s per test run).
  At most 14 steps per task, context 16k, thinking off. The score is the hidden test.
- `c0_run.sh`: runs both Bonsai models on the laptop GPU; refuses if the GPU is busy.

Self-check without a model: `python3 experiments/agent/agent_bench.py --fake --out /tmp/c0-fake`
(writes each reference solution and passes 8/8; hidden tests fail on an empty project).

Outputs per run: `summary.json` (hidden pass rate by model and level, said-done, own tests
passing, invalid actions, steps, tokens, time), `runs.jsonl` (per task, with final files),
`transcripts.jsonl`, `gpu.csv`.

`--tests-first`: two conversations per task. First the model writes one test file from the task
alone (up to 3 tries, must compile). Then a fresh conversation sees the task plus those tests,
marked locked (writes to test files are refused), and writes the code. Same 14-step budget in total.

## Real use case: build a small CLI tool (`real_run.sh`)

The everyday server setup (PrismML fork, Bonsai-2-9B PQ2_0 + MTP, 2 drafts) drives the same loop on
`budget_cli` (`project_tasks.py`): a JSON-backed expense tracker with `add/list/summary/delete`,
argparse, exact money and error handling, up to 30 actions or 15 min. Its 9 hidden tests run the program
as a command. Then `roman`, `lru` and `csv_stats` (5 min each) for comparison with the earlier Q2_0 runs.
`run` now takes arguments (`"budget.py add 5 food"`). `report.py RUN_DIR` prints the paste-back summary.

## Our own code (`run_codebase.sh`)

The agent works on a real file from this repo: `json_constraint.py`, cut at run time from
`experiments/llmasm/bonsai/serve.py` (the JSON-schema checker behind `response_format`), with a small test file for
what already works (`codebase_tasks.py`). Two real gaps, each with hidden tests that fail on the unchanged code:
`json_arrays` (add `minItems` / `maxItems` / `minLength`) and `json_enums` (enum/const with numbers, booleans or null
accept any value today, and a string+null enum crashes). The agent gets an `edit` action (replace one exact,
unique snippet) and reads files with line numbers. It runs first on our no-CUDA engine (`serve.py`, daily
single-chat setup: Q2_0 + 4-bit MTP, tuned profile, 32K), then on the PrismML fork llama-server (PQ2_0-MTP,
2 drafts), up to 8 min per task. `report.py RUN_DIR --diffs` prints what each model changed.

## Sandbox (required for model runs)

Code the model writes runs only inside `sandbox.py` (bubblewrap: no network, no home directory, credentials or
`/etc`, only the task folder writable, address-space / CPU / file-size / process limits, whole tree killed on
timeout). `agent_bench.py` runs the sandbox self-check first and refuses a model run if it fails; `--fake`
(our reference solutions) may run without it. Check a machine with `python3 experiments/agent/sandbox.py`
(needs `sudo apt install bubblewrap`, and on Ubuntu 24.04+ the AppArmor profile in `apparmor-bwrap`; run as a
normal user, not root).
