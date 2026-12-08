# 27B planner + 9B workers: results (paused 2026-12-08)

Thread "Build a 27B planner with 9B worker agents". The user's design: Bonsai-27B on the CPU plans and decides,
Bonsai-9B agents on the GTX 1060 act on its events as they stream, results flow back. Paused by the user on
2026-12-08 ("Pause the 27B on CPU") after the first end-to-end runs. Everything below was measured on the laptop
(i7-8750H 6 cores, 7.6 GiB RAM + 20 GiB swap, 5400 rpm HDD) unless marked as cloud.

## What works

| Piece | Result |
|---|---|
| 27B on the CPU (PrismML fork llama-server, `-ngl 0`) | loads and runs next to the 9B agents; RAM holds with `-ub 64` |
| CPU PTQ1_0 kernel (`cpukern/`, fork patch, `GGML_PTQ1_GEMM=0` reverts) | prompt reading 1.84 → 4.4 tok/s (2.4x), bit-identical output; decode unchanged at ~1.5 tok/s |
| 9B agents while the 27B runs | unaffected: ~100 tok/s across 4 agents |
| Event stream (`PROTOCOL.md`, GBNF grammar) | every 27B line parses; first TASK ~64 s after the request with a cached prompt |
| Live hand-off | TASK lines reach a 9B agent ~1 s after the line completes; answers return before the 27B finishes |
| Orchestrator (`orchestrator.py`) | full loop works: dispatch on line, `after` dependencies, per-agent copies, gated merges, line-boundary interrupts, READ, REVISE cancel; self-check with scripted models passes 13/13 and 15/15 |

## What did not work

Three end-to-end runs on the `json_enums` codebase task (the 9B alone fails it): hidden tests 5/13 each time, the
same score as the unchanged code. No coder change was merged.

- **The 27B is too slow to steer live.** With the agents running it read prompts at ~2.1-2.3 tok/s (4.4 alone) and
  decoded ~1 tok/s, so each turn took 2.5-6 minutes: about 5 turns in 20 minutes.
- **It did not issue coder work.** Runs 1-2: it kept asking for code (WAIT, READ) instead of assigning a coder.
- **The 9B workers were unreliable as agents.** Hallucinated file content after `read` (fixed with string caps),
  off-task edits by the tool agent (fixed with a role guard), context overflow at 12K (13.7K prompt), and replies that
  stopped mid-thought without a JSON action.

A fourth run (`json_arrays`, 2 agents × 24K, 30 min), already running when the pause came: hidden 5/15. Coder c0
started only at 461 s (both agent slots busy loading/surveying), its change failed the tests and was not merged; the
27B used READ twice and never issued a second coder task (7 turns, 2518 prompt tokens in 1009 s).

## Lessons

1. **RAM is a cliff, not a slope.** The 27B touches ~5.4 GB of weights per token; with ~4.5-4.9 GB of page cache
   left, every token re-reads the overflow from the HDD (decode fell to 0.1-0.3 tok/s). llama.cpp's default
   ubatch buffer alone was enough to tip it; `-ub 64` fixed it. Start the 9B first: its load evicts the 27B.
2. **The fork re-decodes PTQ1_0 weights per prompt token.** Decoding each row once and reusing it for up to 64 tokens
   gives ~2.4x on prompt reading without changing any output bit. A further gain would need a lossy activation
   format (parked under the "identical output" rule).
3. **A slow planner should not sit on the critical path.** Workers that wait for the planner's first TASK idle for
   minutes; starting a coder on the whole goal at t=0 is better. The 27B fits a reviewer role (few, high-value
   decisions) better than a live planner on this machine.
4. **Never print command lines in laptop logs**: one held the cloudflared tunnel token.

## If resumed

- 27B as a reviewer at checkpoints (review a diff, judge failing tests, approve), not a live planner.
- Bigger agent context (2 agents × 24K) and a fix for worker replies that stop without a JSON action.
- A faster host would change the picture: with ≥16 GB RAM and NVMe the CPU 27B stops thrashing, and the kernel's prompt
  gain shows in full (cloud check, 15 GB RAM: pp32 2.14 → 4.79 tok/s, tg 1.2).
- `run_orch.sh` (TASK, MAX_S, AGENTS, ACTX) reruns the end-to-end test; the json_arrays run with 2 × 24K is ready.

Files: `run_feas.sh` / `feas_probe.py` (step 1), `cpukern/` + `run_cpukern.sh` (kernel), `PROTOCOL.md`,
`orchestrator.py` + `run_orch.sh` (steps 2-4), `../agent/` (worker harness from branch lpy3cs).
