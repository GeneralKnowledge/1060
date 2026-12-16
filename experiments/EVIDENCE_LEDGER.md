# Cross-PR test and dependency ledger

Version 1, 2026-12-13 07:4xZ, integration thread. **Docs only:** nothing here was re-run for this ledger except where it says "re-run today".
Sources: PR bodies (live GitHub, 07:3xZ), each thread's recorded results, and the laptop summaries the coordinator relayed.

## 0. How to read it

**Evidence levels.** A result counts only at the level it actually reached.

| Level | Meaning | What it can support |
|---|---|---|
| **P** PR-described | A claim in PR text with no run record we can point to (or the record is older than the code) | Nothing beyond "the author says so" |
| **L** Locally executed | Unit tests or self-tests run on CPU (cloud container or a dev box): pass/fail, no performance numbers | Logic and contract correctness on the tested inputs |
| **C** Cloud measured | Numbers produced in the cloud: CPU stand-in models, cloud CPU runs of real weights. **C-sim** marks timing models and simulations | Relative comparisons. C-sim gives hypotheses only, never GPU performance |
| **G** Laptop measured | A run on the GTX 1060, with a summary and an output directory on the laptop | Real performance and exactness on the target hardware |

**Reproducibility (Repro column).**
- **S**: a script plus an output directory exist; the run can be repeated with one command.
- **D**: deterministic. Bit-identity and test pass/fail repeat exactly; timings repeat within noise.
- **N**: a noisy timing; compare only within one session (interleaved or same-session A/B).
- **X**: environment-bound (needs a person, a sudo install, a download, or a specific laptop state).

**CI.** The 1060 repository has **no GitHub Actions workflows at all** (`actions/workflows` total 0), so no PR here has CI. Checked heads 6ad6cf0, 56a2561, 45c715f, ea7352e and cc90c22: 0 check runs. Every result below rests on recorded runs, not CI. ixOS PR 545 is the exception: rust, MSRV + cargo-deny and fresh-app CI pass.

**Reviews.** No submitted GitHub reviews or inline threads on PRs 33–42. Reviews happened in project threads and are recorded as decisions in section 4.

## 1. PR map and dependencies

| PR | Head | Base | Draft | Depends on | Depended on by |
|---|---|---|---|---|---|
| 31 JSON fast path, enum fix, coding-agent harness | lpy3cs b8d0050 | gkdu7e | no | – | 39 (includes it), 40 |
| 32 PTQ1_0 repack + kernels | 0fny9m 142c1db | gkdu7e | yes | – | 33, 36 (based on it), 40 |
| 33 Quantised KV (lossy, opt-in) | 0olwcf 1cdace8 | 0fny9m | yes | 32 | – (off the line) |
| 34 Multimodal assistant | dhob72 67463e9 | gkdu7e | yes | serve.py on gkdu7e | – |
| 35 MHFP-0 | dx1q71 6f77ab4 | main | yes | – | – (Track B, separate repo decision) |
| 36 PTQ1 width specialisation | research/… a74f2d8 | 0fny9m | yes | 32 | 40 |
| 37 Digital resident | 7gt8wp 56a2561 | main | yes | 41 pathway/0.1 (by path) | 41 Lab, 42 traces |
| 38 EAS rounds 1–2 | ek8nr5 73a7dfb | qzjcry | merged into qzjcry | scheduler step 3 | 42 |
| 39 Governed tool use | 7nxflw ea7352e | gkdu7e | yes | 31, 40 contracts | resident chess skill (later) |
| 40 Merge wave 1 + contracts | xbco12 6ad6cf0 | gkdu7e | yes | 31, 32, 36, qoga3z, ic3som, qzjcry, hdurxi, qcz8ku | 41 (stacked), every contract user |
| 41 Self Model + Evolution Lab | a2qqwr cc90c22 | xbco12 | yes | 40 (validator, memory/1.0), 37 (Lab runs the resident) | 37 (pathways) |
| 42 EAS round 3 | ek8nr5 45c715f | qzjcry | yes | qzjcry policy, 37 c19ce09 (by path) | – |
| ixOS 545 Rust conformance | xbco12 6e51ebd | ti54vz | yes | 40 fixtures | iPhone entity |

Branches in the wave 1 trial with no PR of their own: qoga3z (scheduler base), ic3som (shared-tile attention), qzjcry (scheduler steps 1–4), hdurxi/qcz8ku (Track A).

**The trial (PR 40, 6ad6cf0) is behind some branch heads.** All of these are opt-in changes or docs:
- qzjcry: 3 commits behind (dc878b7, chunked pinned pool);
- ic3som: 1 behind (f1c57a2, AHASHDONE);
- qcz8ku: 1 behind (c9676dc, C64 diagnostic);
- PR 36: 4 behind (RS=3 opt-in, RA_GATE.md).

Refresh the trial after the queued B/D rerun reports, so that the rerun's commit stays the one measured.

## 2. Ledger

Columns: **Lvl** (evidence level), **Repro** (S/D/N/X), **Needed by** (who relies on the result).

### 2a. Merge wave 1 and contracts (PR 40, ixOS 545)

| Test | Lvl | Env | Commit | Result | Repro | Needed by |
|---|---|---|---|---|---|---|
| Contract conformance, Python | L (re-run today) | cloud CPU | 6ad6cf0 | 10/10, VERSIONS.json matches | S D | 39, 41, 42, ixOS |
| Contract conformance, Rust (entity-core) | L + CI | cloud + GitHub CI | ixOS 6e51ebd | 32 unit + 10 contract tests; CI green | S D | iPhone entity |
| Mutation checks (relabelled fixture; non-consuming approvals) | L | cloud CPU | 90a09bb | both caught by both suites | S D | contract trust |
| serve_absent_fields (fake engine) gkdu7e vs merged | L (re-run today) | cloud CPU | 6ad6cf0 | agents and policy identical; single mode GEN C vs GEN S (PR 31, expected) | S D | wave 1 gate |
| serve_selftest plain, --agents 4, --agents 2 --agent-policy, merged head | L (re-run today) | cloud CPU | 52c36c1 | ALL OK ×3 | S D | wave 1 gate |
| 11 C tools build, merged head | L | cloud gcc | 52c36c1 | 0 warnings | S D | wave 1 gate |
| Merged cubin `.text` vs parents | L | cloud NVRTC 12.6 | cd149cd | non-PTQ1 167/167 = gkdu7e; shared-tile = ic3som; diffs = PR 32 PTQ1 + ra renumbering | S (NVRTC non-det for ra) | wave 1 gate |
| Wave 1 run 1 A: builds + CPU tests | G | laptop | 94239f1 | pass | S D | wave 1 gate |
| Wave 1 run 1 B: base vs merged default requests | G | laptop | 94239f1 | all shared texts identical (plain9 9/9, agents9 9/9); 5 server failures: base int-enum ×2, ptq9 base pinned mem, 27B default ctx on both | S N | wave 1 gate |
| Wave 1 run 1 C: ra/rs kernels on merged cubin | G | laptop | 94239f1 | all bit-identical | S D | wave 1, 36 |
| Wave 1 run 1 D: agent splits | G | laptop | 94239f1 | 4 ag 0/4/0; W8 4/3/1; W16 4/8/4; all 5 genuine = fr@18 (6652 vs 293), logits <0.5, old vs new unknown | S D | wave 1 gate |
| Wave 1 rerun B (w1-20261213T121523Z) | G | laptop | 9859d65 | 0 server failures. Q2 9B plain 9/9, agents 9/9, JSON GEN S = GEN C 2/2 identical. **PTQ1 9B 7/9 differ, 27B 3/5 differ** (PR 32 prompt defaults suspected) | S N | wave 1 gate |
| Wave 1 rerun D, widesplit base vs merged same session | G | laptop | 9859d65 | **base also fails the 0.1 line** (W8 1, W16 4 genuine); merged W8 1, W16 4 genuine, W16 identical to base; W8 split set moved (4 new, 3 gone); merged W8 fr@18 = same token and picks as base W16 (gap 0.027, diff 0.133) | S | wave 1 gate |
| Wave 1 attribution (ptq9rev/plain27rev + W8 twice per tree) | G | laptop | b1d09bc | **PASS**: with PR 32's two prompt reverts, PTQ1 9B 9/9 and 27B 5/5 identical to base, so the differences are exactly those defaults. W8: base differs run to run (2 vs 4 splits); merged same twice = base run 2, so the merge adds no split | S D | wave 1 gate |

### 2b. Engine (PRs 31, 32, 33, 36 and branches in the trial)

| Test | Lvl | Env | Commit | Result | Repro | Needed by |
|---|---|---|---|---|---|---|
| PR 31 GEN C vs GEN S, 6 requests × 2 | G | laptop | db47f3c | 6/6 identical, 61.2 → 73.2 tok/s | S N (`json_runs/20261208T0247Z`) | 31 default, 39, 40 |
| PR 31 enum fix self-test | L | cloud | b8d0050 | pass | S D | 31, 39 |
| PR 31 coding agent on own code | G | laptop | lpy3cs | 0/2 tasks (9B) | S N | – (finding) |
| PR 32 repack exactness 4B/9B/27B | G | laptop | 2a8e29b | 201/201, 202/202, 402/402 tensors exact; 27B = PrismML value for value | S D | 32, 33, 36, 40 |
| PR 32 PTQ1 kernels vs reference `k_ptq1_r*` | G | laptop | d4cfd2b+ | bit-identical (9B, 27B) | S D | 32, 40 |
| PR 32 family on served path | G | laptop | ad348cf | 9B 57.9 → 59.6 tok/s, ctx +39%; 9B ids 1 exact / 2 near-tie / 1 genuine (token 102, fp32 prefers PTQ1) | S N | 32 default decision |
| PR 32 MTP with PTQ1_0 | G | laptop | 0fny9m | 83.9 vs Q2_0 86.7 tok/s, exact per column | S N | 32 |
| PR 36 gate C: ra5–7 exactness | G | laptop | af8fe16 | 126/126 set + 126/126 add exact | S D | 36, 40 |
| PR 36 paired E2E RS2/RS1 (95% CI) | G | laptop | 146ce95 | w5 1.0275, w6 1.0140, w7 1.0150, w8 0.9811 | S N | 36 default (kept 1) |
| PR 36 split classification | G | laptop | da454ce | 12/12 near-tie, 0 genuine | S D | 36 |
| PR 36 RS=3 mode (ra3–7, w8 g8w4) | L | cloud build | cfc0f16 | compiles; **not GPU-run as mode 3** | S | 36 |
| PR 33 KV 8/4/3-bit quality + speed, 32K | G | laptop | fc2bb9b | q8rot +0.22% PPL; 3-bit fails | S N | 33 |
| PR 33 long 64K/120K | G | laptop | 9eeed9c | q8 +0.03% @120K; K8/V4 +0.15%, speed gate failed then | S N | 33 |
| PR 33 K8/V4 speed-ups | G | laptop | bb3f8be, 1cdace8 | bit-identical K8/V4 vs K8/V4; 25.43 vs fp16 27.10 tok/s @32K | S N | 33 (opt-in decision 00:31Z) |
| Shared-tile kernel (ic3som) | G | laptop | c641a31 | bit-identical all cases; per-layer 1.62–5.13× | S D | 40, paper |
| Shared-tile E2E same-session A/B, 64K | G | laptop | a01dd60 | 4/8/16 agents 1.30/2.26/3.75×; exact 4/4 | S N | paper, CCI |
| **Shared-tile §5c steps 2–3 (overnight)** | G | laptop | 0ee758d | **ids bit-identical vs solo 16/16 at 64K; on vs off 80/80 sequences at 8K–64K × 3 text sets**; states 76/80 (4 unverified = harness hash timing, fixed f1c57a2); 16-agent 1.80/2.36/3.05/3.74× at 8/16/32/64K | S D/N | paper, default decision (still opt-in) |
| Scheduler sched_all A/B/C/D | G | laptop | 7d24e85 | parallel always wins; width hold no effect; spill 8 ms/state, 6 GB/s; 308 MiB pinned alloc refused → dc878b7 | S N | qzjcry, 42 |
| Track A narrow-tile verify, E2E | G | laptop | d8d41a1 | ids identical, **slower** end to end (k4 33.4 → 36.2 ms) | S N | Track A |
| Track A 3-draft loop | G | laptop | d8d41a1 | exact 10/10; nd3 0.837× short, 0.960× 8K → adaptive stays | S N | Track A |

### 2c. Applications (PRs 34, 35, 37, 39, 41, 42)

| Test | Lvl | Env | Commit | Result | Repro | Needed by |
|---|---|---|---|---|---|---|
| PR 39 runtime unit tests | L | cloud | ea7352e | 19 pass; contracts 3 pass; chess 7 pass | S D | 39 |
| PR 39 oracle / random benchmark | L | cloud | c2e4224+ | 42/42 every format / 0/42 | S D | benchmark validity |
| PR 39 cloud stand-in Qwen3.5-0.8B | C | cloud CPU | pre-81a5bfd | native 23/40, JSON 5–6/40 (prompt since changed: not comparable) | S N | – |
| **PR 39 Bonsai-9B tool use (overnight)** | G | laptop | 81a5bfd | **native 36/42, schema 17/42; discovery 1/5**; rec_name_search, perm_ban_approved fail | S N | 39, resident tools |
| PR 39 coding-agent sandbox on laptop | G | laptop | 81a5bfd | **FAILED**: bwrap loopback (Ubuntu 24.04 AppArmor userns); needs sudo profile install | X | coding-agent runs (blocked by user rule) |
| PR 37 resident sim, 6 seeds, fake 9B timing | C-sim | cloud | 7gt8wp | 6.5% msgs → inference, 0.8% interruptions | S D | 37, 42 |
| PR 37 four tests + pathway replay gate | L | cloud | c8b3c68 | 26 behavioural + 1 replay/coverage = 27/27 | S D | 37, 41 |
| PR 37 30-day × 5 seeds (D1 scope, fake speaker) | C-sim | cloud | ceb54a4 | multiseed 123/130 off, 125/130 on; gate 0/0/0 | S D | 37 |
| **PR 37 real Bonsai-9B, 2 seeds** | G | laptop | 155f31d | PASS: inference 8.6/9.4%, 0% interruptions; found echo + self-address → filter 56a2561 **not yet re-run on 9B** | S N | 37 next stage |
| PR 41 Self Model + Lab tests | L | cloud | 11af7df | 85/85 (fake speaker, PYTHONHASHSEED pinned) | S D | 41, 37 |
| PR 42 EAS round 3 sim | C-sim | cloud | 45c715f | 21 tests; 256 residents 7.5% busy, interactive p95 ~2.5 s; lockstep 156 s | S D | 42 |
| EAS real replay, resident window (109 req) | G | laptop | qzjcry | policy vs today's rule: interactive p95 5.03 → 4.52 s; bg p95 4.4 → 70 s (starvation at W=0) | S N | 42, scheduler default |
| **EAS real replay, hungry trace (77 req, overnight)** | G | laptop | 7d24e85 (sched_all part C) | **interactive p50 461 → 1.1 s**, p95 519 → 86 s (head-of-line behind bg in replay ordering); window tok/s 10.6 → 14.4 (**+35%**) | S N | 42, scheduler default |
| PR 34 multimodal 4-turn | C | cloud CPU, Qwen3-0.6B stand-in | 67463e9 | pass | S D | 34 |
| PR 34 with 9B / GPU vision / mic + camera | – | – | – | **not run** | X | 34 |
| PR 35 MHFP-0 tests | L | cloud CPU | 6f77ab4 | 52 pass | S D | 35 |
| PR 35 training run | – | – | – | **not run** (needs go + data download) | X | 35 |

### 2d. Agent-mode scales: per-32 vs per-64 (PR 43 trade-off, merged in wave 2)

Same probe, same prompts (autotune set: en, code, fr, zh), same widths, **different sessions**. Rows: exact / near-tie / genuine
agents by the 0.1-nat line; "genuine" details give the smaller top-2 gap and the largest logit difference over shared top-16.

| Setting (run) | 4 agents vs single-stream | 8 agents vs alone | 16 agents vs alone | Genuine splits: gaps, max logit diff | Run to run |
|---|---|---|---|---|---|
| per-32, gkdu7e base (w1-…121523Z) | – | 5 / 2 / 1 | 4 / 8 / 4 | W8 fr@59 gap 0.067, diff 0.123; W16 fr@18 ×4 gap 0.027, diff 0.129 | **varies** (2 vs 4 W8 splits, w1-…124609Z) |
| per-32, wave 1 merged (w1-…124609Z) | 0 / 4 / 0 (w1-…055834Z) | 4 / 3 / 1 | 4 / 8 / 4 | W8 fr@18 gap 0.027, diff 0.133 | same twice |
| **per-64, wave 2 merged (w2-…191601Z)** | 0 / 2 / 2 | 2 / 1 / 5 | 6 / 6 / 4 | W8 en@68 ×2 gap 0.041 diff 0.111; fr@59 gap 0.096 diff 0.130; zh@47 ×2 gap 0.016 diff 0.104/0.109. W16 zh@63 ×4 gap 0.030 diff 0.152 | same twice |

Reading (user wording, 19:51Z): per-64 shows a measurable increase in near-boundary decision changes, with some
genuine ranking changes, and no observed benchmark-score regression (bundle 3: GSM8K 41/50 and code 10/10 for both,
1 flip each way). Observed genuine counts are 0 vs 2 (4 agents), 1 vs 5 (W8), 4 vs 4 (W16); the largest logit
difference at a split is 0.133 vs 0.152, and every per-64 genuine split has a top-2 gap of 0.096 or less, mostly
0.041 or less. These are **observed results under two operating points in different sessions, not a causal count**:
the base engine's W8 splits vary run to run, so not every difference can be attributed to per-64.

Status: **per-32 = exact compatibility reference** (`BONSAI_SV_SCALE=32 BONSAI_PF_SCALE=32`, exact vs gkdu7e,
agents9rev). **per-64 = separate, non-exact operating point** with measured throughput benefit and documented decision
changes; not promoted as an unconditional replacement for per-32 on this evidence. Paired follow-up: `run_scale_ab.sh`
alternates per-32 and per-64 in one session (order 32 64 64 32, same prompts, greedy, fresh server per probe).

**Paired result (scaleab-20261214T013419Z, 8977da9, laptop, rc 0).** Counts are agents exact / near-tie / genuine per round.

| Setting | 4 agents vs single-stream | 8 agents vs alone | 16 agents vs alone | Splits over 2 rounds (near / genuine) | Max logit diff | Largest genuine top-2 gap |
|---|---|---|---|---|---|---|
| per-32 | 4 / 0 / 0 both rounds | 4 / 3 / 1 | 4 / 8 / 4 | 32 (22 / 10) | 0.133 | 0.055 |
| per-64 | 4 / 0 / 0 both rounds | 2 / 1 / 5 | 6 / 6 / 4 | 32 (14 / 18) | 0.152 | 0.041 |

Top-2 gap (smaller side) of every split: per-32 <0.01: 12, 0.01-0.025: 17, 0.025-0.05: 2, 0.05-0.1: 1, >=0.1: 0;
per-64 <0.01: 16, 0.01-0.025: 4, 0.025-0.05: 12, 0.05-0.1: 0, >=0.1: 0. "STATE alone on another agent slot": all
identical in all four wide runs.

Paired view: 31 split positions, only 2 split under both settings. Within a setting the splits repeat in every
round (one exception: per-32 W8 agent 6, fr token 59 in round 1 vs token 18 in round 2). So, unlike the cross-session
table, the per-32 vs per-64 differences here are attributable to the scale setting rather than session noise:
per-64 changes WHICH decisions flip (16 positions, 14 of them per-64 only) and raises genuine agent-splits per
round from 5 to 9, but every changed decision under either setting has a top-2 gap below 0.1 and per-64's genuine
ones are all 0.041 or less (recurring: zh token 63 gap 0.030 at W16, en token 68 gap 0.041 at W8; per-32's: fr
token 18 gap 0.010 at W16). The 4-agent probe was exact for both settings in this session (the wave 2 gate had
0 / 2 / 2 for per-64), so the 4-agent result is not stable across sessions. Status unchanged: per-32 reference,
per-64 separate non-exact operating point.

### 2e. Merge wave 3 trial gate (xbco12 5f46598 vs gkdu7e f55fdf0, w3-20261215T212212Z, laptop, FAILS=0)

| Test | Lvl | Result | Repro |
|---|---|---|---|
| B: before/after, MUST-identical configs (plain9n0, ptq9n0, agents9x32, agents9x64, json9; plain27n0 too) | G | all identical to gkdu7e | S D |
| B: report-only trial defaults (narrow prompt passes) | G | plain9 p0@484 p1@151, ptq9 p0@506 p1@51 p3@278, plain27 p0@338; deterministic | S D |
| B classification, engine level, cold, same 4 prompts (w3cls-20261216T063048Z, 22d33b1) | G | 2 of 6 reproduce, both near-tie: plain9 p0 token 106, gaps 0.015 / 0.051, max logit diff 0.061; ptq9 p3 token 55, gap 0.046 (cold re-prefill at the split gives both engines the same pick, so the split comes from the generated history's layout, not from different logits at that point). plain27 4/4 exact. The other 4 appear only through serve.py with the laptop's tuned profile: unclassified | S D |
| K: shatt_test, 64-row and variable-width tiles vs k_attn_tp | G | all bit-identical; VW W4 4.00x, W8 4.23x, W16 4.57x, 62K 5.13x per layer | S D |
| P: 16 agents through a recycled pool (W7 private docs arms B/C/D; W1 shared doc follow + SPF twice) | G | 16/16 exact every arm; 0 zero-token takes; W1 SPF took 15, saved 101,280 tokens, TTFT 27.7 s vs 212 s follow | S D |
| T: shatt_stress recycle/replace/midsplit, STA on (VW), 300 MiB pool | G | 16/16, 6/6, 8/8 exact; sh_invalid 0; cow 0 (CoW still untested) | S D |

## 3. Gaps and stale PR text

**Out-of-date PR text** (the PR text understates the evidence):

| PR | Says | Actually |
|---|---|---|
| 36 | "5–7 kernels not compiled or measured" | Compiled, gate C exact, paired CI, 12/12 near-ties; RS=3 opt-in added (RA_GATE.md) |
| 37 | "9B run hasn't run yet"; 11 tests | 9B ran (155f31d); 27/27 + 30-day multiseed |
| 39 | "Not yet run on the GTX 1060" | 36/42 native on 9B; sandbox failed on laptop |
| 42 | "Next: real-engine replay" | Two real replays ran |

Each owner thread should update its own PR body; this ledger does not edit them.

**Evidence still missing**, by gate:
1. **Wave 1 (PR 40)**:
   - user decision: do PR 32's PTQ1 prompt defaults (half-block GEMM, 9B per-64) ride in wave 1, or stay opt-in (trial 1e: exact defaults);
   - base W8 agent splits are not deterministic run to run (pre-existing, gkdu7e);
   - the trial refresh to current heads.
2. **PR 37**: a 9B rerun after the 56a2561 format filter.
3. **PR 39**:
   - the laptop sandbox (needs the user's sudo AppArmor install);
   - a discovery fix measured on the 9B (`--discovery`, built ea7352e, not run);
   - chess on the laptop (needs Stockfish).
4. **PR 42 / scheduler**:
   - the replay ordering fix for the 86 s p95 (designed, not built);
   - `--agent-bg-wait-weight 0.25` on the real resident window.
5. **PR 36**: RS=3 as a mode on the GPU (same kernels already measured).
6. **PR 34**: the 9B, GPU vision, and real microphone and camera.
7. **PR 35**: a small controlled training run.
8. **Shared-tile**: AHASHDONE rerun of the 4 unverified states (folds into the next bundle).

## 4. Decisions on record (the result they rest on)

| Decision (by user) | Rests on |
|---|---|
| fp16 KV default; K8/V4 opt-in (12-13 00:31Z) | PR 33 G runs |
| PR 36 default RS=1; RS=3 opt-in (07:05Z) | PR 36 paired CI + classification |
| Shared-tile stays opt-in until §5c complete | §5c steps 1–3 (G), steps 4+ not run |
| Adaptive MTP stays; DFlash verdict unchanged | Track A lvnarrow + mtp3 (G) |
| GEN C default (PR 31) | json_runs A/B (G) |
| No coding-agent model runs outside sandbox | PR 39 sandbox (laptop fail = blocked) |
| pathway/0.1 frozen | PR 41 tests (L) |
| No merge into gkdu7e/main before wave 1 rerun reviewed | this ledger, 2a |

## 5. Upkeep

- One row per result that a decision or another PR relies on. Routine reruns that confirm an existing row only update its commit.
- When a PR text and this ledger disagree, the later recorded run wins, and the row says which run.
- The integration thread updates this file after each laptop bundle that touches a listed PR. The copy in PR 40 (`experiments/EVIDENCE_LEDGER.md`) follows this one.
