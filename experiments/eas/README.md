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
