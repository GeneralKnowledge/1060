# G0: is Qwen4 worth distilling into a Bonsai student?

Gate G0 of the Qwen4 -> Bonsai track (`../PLAN.md`, section 5). One private Kaggle run on 2x T4, about 6.5-7 h:

| arm | model | runtime | where | benchmark |
|---|---|---|---|---|
| T-iq2 | Qwen4-35B-A3B UD-IQ2_XXS (n-gram table on CPU) | stock llama.cpp (newest release with Qwen4) | GPU 0 | core, thinking off |
| T-iq2-think | same | same | GPU 0 | gsm8k + math500 + mbppplus core, thinking on (if time) |
| K4 / K4-think | Ternary-Bonsai-2-4B Q2_0 | PrismML fork (pin of bundle v8) | GPU 1 | core off / reasoning subset on |
| K9 | Ternary-Bonsai-2-9B Q2_0 | PrismML fork | GPU 1 | core, thinking off |
| F4 | Qwen3.5-4B Q8_0 (the student's FP start) | stock llama.cpp | GPU 1 | core, thinking off |
| T-q4 | Qwen4-35B-A3B UD-Q4_K_XL | stock llama.cpp, split over both T4s | GPU 0+1 | core, thinking off, + fidelity |
| T-iq2-dev | Qwen4 IQ2_XXS | stock llama.cpp + llama-imatrix | GPU 0 | DEV items only (maths/code/STEM/knowledge): routing counts + input energy per expert per layer |
| C1-noPLE | Qwen4 IQ2_XXS with the n-gram table zeroed (exact PLE removal) | stock llama.cpp | GPU 0 | core, thinking off |

Benchmark: capability benchmark v1 (PR 47) at its pinned commit, core tier (1,030 frozen items), greedy, 4 server
slots, same graders. Bonsai runs here on the PrismML fork, not our engine, so every arm shares one runtime family;
the laptop's K0 (our engine) stays the study's reference for the 9B.

Fidelity: 48 dev prompts (never eval), IQ2 generates 128 greedy tokens with top-20 log-probs; the Q4 teacher is
then teacher-forced on the same tokens. Reports top-1 agreement and a top-20-union KL. This decides whether the
cheap 2-bit teacher's logits are good enough as KD targets.

Expert statistics and C1 are measurements for the separate direct-compression track (thread "Compress Qwen4
directly without training"); they ride here because the teacher is already loaded. `experts/expert_stats.json`
holds per-layer counts and energies for its selection/merging work. `zero_engram.py` makes the PLE-free shard as a
sparse copy (no extra disk); `make_calib.py` and `expert_stats.py` build and read the imatrix files.

Gate: continue with the 4B student if T-iq2 beats K4 by >= 5 points macro on core and the paired 95% CI on
gsm8k, math500 and mbppplus all exclude 0; otherwise stop or move the student to the 9B shape (headroom over K9
is reported too).

    ./run_kaggle.sh     # from the laptop (Kaggle login there); REPORT.md comes back in out/distil-q4-g0/g0/
    DRY=1 W=/tmp/g0dry CAP_DIR=<capability dir> bash g0_entry.sh   # plumbing check with stand-in servers, no GPU

Model replies (benchmark texts) stay in the private Kaggle output (`g0/private/`), never in the repo.
