# Entity Activity Scheduling (EAS)

The activity manager between the persistent entity (what it wants to do) and the inference scheduler (how compute is
used), plus a simulated Discord community experiment. Design: [DESIGN.md](DESIGN.md). Results: [RESULTS.md](RESULTS.md).

| File | What |
|---|---|
| `activity.py` | Activity classes, `Activity.to_request()` (scheduler contract), `ActivityManager` (budgets, spare capacity, agenda), `SocialJudge` stand-in |
| `policies.py` | The behaviours: `Chatbot`, `BatchedObserver`, `Entity` |
| `community.py` | Synthetic community, noisy observation, user-reaction model that scores bot posts |
| `gpu_sim.py` | Pass-level timing model of the 9B agent engine (slots, resident state, pausing, FIFO vs EAS) |
| `run_sim.py` | Runs the experiment, writes `results/<tag>.json`, prints tables |
| `test_eas.py` | `python3 -m pytest -q experiments/eas` |

Stdlib only, CPU only; no model, no downloads, no GPU.

## Round 3: the real resident (shared-chat day loop)

    git worktree add --detach /tmp/sc origin/claude/project-thread-7gt8wp      # PR 37, experiments/sharedchat
    python3 resident_trace.py --sharedchat /tmp/sc/experiments/sharedchat --residents 256 --days 3 --jitter-min 30 --out /tmp/r256j.jsonl
    python3 trace_sim.py /tmp/r256j.jsonl --populations 1,16,64,128,256 --out results/resident-pop-j30

`traces/resident-256-j30-w136080.jsonl` is the busiest interactive 10 minutes of that trace (109 requests from 256
residents) for the real-engine replay: `TRACE=... WINDOW=136080 MINUTES=10 run_eas_replay.sh` (fresh prompts).
