# NCM-to-LLM text bridge: measurement plan (v3.2, FROZEN; STOPPED after B1)

Status: research plan only; scope frozen by the user after v3 review (2026-12-12 15:32Z): no arm S, shared trunk, tree attention or other model family at this stage. v1 2026-12-12 14:3xZ; v2, v3, v3.1 and v3.2 the same day after the user's reviews (changes listed at the end). No training, downloads or laptop runs are authorised by this plan. It starts after the 1060 LLM experiments and MNCM Phase 1 report back.

Central question: can a concept-level prediction let Bonsai-9B (our no-CUDA engine on the GTX 1060) skip enough of its sequential work to beat adaptive MTP end to end, at equal or better answer quality? A predictor that only looks good in isolation does not count.

Related threads, and what this plan does not repeat:
- "Prototype an NCM-inspired DFlash draft head" (branch `claude/project-thread-ybakb4`, `experiments/ncm_draft/`): a short-horizon head that reads the verifier's recent hidden states every step and drafts one block. The bridge plans the whole answer (or long sections) once from the prompt, re-plans only at block boundaries, and its plan can also go into the LLM's prompt. The DFlash result is a baseline here; the bridge must justify itself with clearly longer useful drafts.
- MNCM (GeneralKnowledge/mncm, thread "Design a multimodal next-concept model"): shared multimodal concept codes. The bridge is text-only with its own tokenizer. If MNCM Phase 1 shows shared codes work, a later version can swap in MNCM's text levels; nothing here waits on that.

## 0. Outcome (2026-12-12 17:57Z): STOPPED after B1

The user stopped the bridge after B1 (decision card: "Stop the bridge and write up"). B2 onward were not run. Code and raw results: branch claude/project-thread-hdurxi in GeneralKnowledge/1060 (experiments/llmasm/bonsai/LVB_RESULTS.md, experiments/ncm_bridge/B1_RESULTS.md).

- **B0 (verify and rollback cost, PASS as a measurement):** one long-verify pass costs 31.0 / 33.5 / 38.4 / 44.1 ms at k = 1 / 4 / 8 / 12 draft tokens against 12.75 ms per token for adaptive MTP; k >= 16 jumps (16-column chunking), so k <= 15 is the practical range. Rollback: ring slot 50.2 MiB, 0.89 ms save, ~0.95 ms restore; save-and-replay costs ~29 ms + 0.8 ms per accepted token. Break-even is ~4.4 accepted tokens per pass at k = 12 with the ring.
- **B1a (lossless ceiling with 27B answers as plans, simulated with B0 costs, not online):** best 0.936x of adaptive MTP (k = 4, ring, cool-down gate); ring k = 4/8/12/15: 0.915/0.896/0.837/0.792x; replay 0.68-0.77x. Code alone reached up to 1.21x. 2.74-3.61 tokens per plan pass, ~49% of tokens via the plan, acceptance bimodal (0 accepted 891 passes, all 4 accepted 781). Below the 1.15x stop line, so the lossless track stops.
- **B1b:** the 27B's answers matched the 9B's on 0/64 prompts; planning took 898 s against 211 s for the whole 9B MTP run.
- **Reading:** even an oracle-quality, much stronger planner cannot pay for verification on Pascal, because a verify pass costs 2.5-3.5 decode tokens and plans diverge from the 9B's own wording early. A trained small predictor would sit below this ceiling. This matches the user's prediction that the first lossless version loses to MTP, and the DFlash Exp A negative result. 

- **Conclusion (user, 2026-12-12 18:00Z): completed negative result.** The plan can save verifier work, but verifying long drafts on Pascal uses up those savings (12 draft tokens: 44.1 ms to verify vs ~153 ms for 12 tokens of adaptive MTP, plus rollback; save-and-replay is especially costly). Three related ideas have now been tested: NCM-inspired short-horizon drafting (DFlash Exp A) negative; longer hierarchical concept plans fail the lossless speed gate (0.936x, a 6.4% slowdown, not a near miss of 1.15x); stronger-model plans are useful as a verification ceiling but not as an online planner (0/64 exact matches: a semantically strong answer is not a useful exact-wording draft). **Semantic compression and exact speculative prediction are different problems:** a representation can keep the meaning of a continuation while dropping exactly the wording that greedy verification needs. The code-only 1.21x is recorded, not pursued. This does not invalidate MNCM, which asks whether shared concepts are useful representations; the bridge asked whether they can accelerate exact autoregressive decoding.
- **Status: stopped, not paused.** v3.2 below and the raw results are kept unchanged. B2 and B3 are not the next experiment; any revival starts from a new hypothesis and a fresh decision.

## 1. What PlanSpec actually showed (verified)

Source: R. Seemann (OST), "Fast but Imprecise? Next-Concept Models versus Autoregressive Language Models, and Fusing Them with PlanSpec", Zenodo preprint v1 22 Oct 2026, v2 24 Oct 2026 (doi 10.5281/zenodo.23607317, CC BY 4.0). Code: github.com/romanseemann/planspec-ncm, Apache-2.0, v1.1.0 archived on Zenodo (doi 10.5281/zenodo.23621492, 734 kB zip of code and result files).

Setup: a released NCM checkpoint (very likely the original NCM paper's WMT14 de-en model; the abstract does not name it or its size, and NCM's published generators are about 100M and 725M) and Qwen3-0.6B as the autoregressive (AR) model, WMT14 translation, one consumer GPU or CPU.

Results (abstract figures):
- NCM writes a 64-token block 6.7x faster than a same-size AR model at batch 1, but its tokenizer and generator lose names far more often than ordinary tokens.
- Precision gating (NCM drafts, AR verifies, exact match required only on number, name and code spans): 26% fewer AR passes, numbers changed in 6/100 sentences vs 11-12 for ungated or entropy-gated acceptance. Lossy.
- PlanSpec (NCM translation given to the AR model as a plan and used as its draft): BLEU 22.7 vs 21.5 / 18.5 for either alone, 41% fewer AR passes, verification itself lossless (fp32 check in v2). But the AR model copies the plan's name and number errors.
- Plan LoRA (follow the plan, take names and numbers from the source): 27.2 vs 24.5 BLEU for the same model fine-tuned without a plan, all 3,003 test sentences. Stacked with prompt lookup: 0.45 AR passes per token, 1.5x wall-clock vs the fine-tuned control on number-heavy sentences, NCM included (28.3 vs 25.5 BLEU).
- v2 also reports a Qwen3-1.7B check and a single-network proof of concept (AR, plan-AR and parallel modes in one net), proof of concept only.

What it does not show:
- One task, translation, where the answer is a near-copy of the source meaning. Free-form answers, maths and code overlap far less with any plan. This is the biggest unknown.
- Tiny AR models (0.6B, 1.7B). With a 9B verifier the plan is relatively worse, so acceptance may drop.
- No comparison with a tuned speculative baseline such as MTP or EAGLE-style heads.
- "No loss" covers verification only. Conditioning the AR model on the plan changes its output, so PlanSpec as a whole is lossy under our rule.
- Single author, preprint, not peer reviewed. Trained weights in the release unconfirmed (the GitHub README could not be read from this session). The NCM checkpoints are task models (WMT14, XSum, OpenWebText), so none can be reused for Bonsai.

## 1b. Framing and related work (user's novelty assessment, 2026-12-12 15:46Z; no scope change)

Claim to aim for (user's wording): **target-aligned hierarchical latent speculation**: a compact multiscale discrete representation of the large model's own predictive state proposes long continuations, with exact token verification and adaptive autoregressive fallback. No claim to have invented NCM, residual VQ, semantic speculation or plan-conditioned generation.

Neighbours to cite and how the bridge differs:
- Next-Concept Modeling (arXiv 2610.14162): the multiscale residual-VQ tokenizer and coarse-to-fine generator are published. The bridge uses that kind of generator to propose text for a larger existing model, not to generate the answer itself.
- PlanSpec (section 1): the closest precedent (NCM output as plan and draft). Differences: target-aligned codes (arm H from Bonsai's own states), strict separation of lossless and conditioned modes, multi-block plans with re-planning, the information rule (no 9B hidden states for unverified tokens), and costs designed around a 6 GB Pascal GPU.
- SemanticSpec ("Beyond Tokens: Semantic-Aware Speculative Decoding for Efficient Inference by Probing Internal States", arXiv 2602.03708; the user cites it as EMNLP 2026): accepts semantically equivalent sequences using hidden-state probes. Different contract: semantic acceptance changes the output guarantee, whereas mode L requires exact tokens. Relevant to mode C/G discussion only.
- CodeBind and related work: shared semantic plus modality-specific codebooks (MNCM's concern, not this plan's).
- Speculative decoding, EAGLE, MTP: the verification foundation; adaptive MTP is the baseline to beat.

Evidence from the DFlash thread (Experiment A, `experiments/ncm_draft/RESULTS.md` on `claude/project-thread-ybakb4`, Qwen3-0.6B, 8-token blocks, cloud CPU): a 4.2M plain DFlash-style head reached 1.67 tokens per pass, the NCM-code head 1.07. Even true codes carry almost nothing in the coarse levels (oracle with levels 1-3 of 5: 1.35 tokens per pass; all levels 6.22, where the finest levels have one code per token); predicting 1024-way codes was harder than predicting tokens; conditioning a token head on predicted coarse codes hurt (it trusts codes that are right in training, wrong at inference). Implication for this plan: our finest level has one code per 4 tokens (180 bits per 32 tokens), so the true-code round-trip gate (median prefix of at least 12 of 32) is a real risk and is the first thing to measure in B3a; the 50/30/20 context mix and scheduled exposure address the conditioning failure but are untested. The bridge's case rests on longer blocks (32-128 tokens, where NCM's hierarchy was shown to work) and on arm H, not on the 8-token setting Experiment A tested.

User's expectations (subjective, to compare against results, not gates): T-proxy learns useful codes (likely); H-proxy beats T-proxy on reconstruction (plausible); H-9B true-code reconstruction good (uncertain); predicted codes give long exact prefixes (difficult); conditioned mode improves some answers (plausible); lossless beats adaptive MTP end to end (unlikely on the first attempt); a later specialised hybrid beats MTP on selected workloads (quite plausible). Expected to work better on predictable text (structured answers, boilerplate, constrained formats, familiar code) than on creative writing, hard reasoning or unfamiliar names, so results are also reported per prompt type. The central tension to report on: compression keeps meaning, but lossless speculation needs exact wording ("A person enters a room and sits down" vs "Someone walked into the room and took a seat"). A negative result that locates where semantic compression stops helping exact prediction is still a result.

## 2. What a concept is, and how it becomes tokens

### 2.1 Blocks and levels
An answer is cut into blocks of 32 tokens of the 9B tokenizer. Each block gets a residual code stack with 4 levels: level 0 has 1 code for the whole block, level 1 has 2 codes (16 tokens each), level 2 has 4 (8 tokens each), level 3 has 8 (4 tokens each). One 4,096-entry codebook per level. Each level quantises the residual left by the coarser levels, so level 0 alone is a usable coarse summary (nested training, as in NCM).

Information budget: 15 codes x 12 bits = 180 bits per 32-token block, 5.625 bits per token, before metadata. Per-plan metadata is a block count (2 bits, 1-4 blocks) and an EOS field of 6 bits: values 0-31 give the EOS position in the last block, 32 means the plan reached its length cap without EOS (the answer continues and a re-plan follows); 33-63 are invalid. 8 bits per plan in total. Reports give the actual packed size including metadata. This makes the trade-off measurable: how much exact token information survives in 180 bits, and how much the decoder recovers from the prompt and the accepted prefix. (For scale: 32 raw token IDs from the 9B's vocabulary take roughly 32 x 17 = 544 bits, so the decoder must supply much of the exact wording from context.)

### 2.2 What is quantised (three arms, two built first)
- Arm T, token-embedding baseline (built first, cheap): the 9B's own input embeddings of the block's tokens, mean-pooled over each level's span. No context, so it measures what plain lexical content gives.
- Arm H, hidden-state concepts (primary): the verifier's contextual residual stream for the answer tokens at one layer, pooled over each level's span. Candidate layers: about 2/3 depth and the last layer before the output norm; a short linear probe (which layer best predicts the next 32 tokens) picks one. This ties concepts directly to what the verifier itself represents.
- Proxy vs real, always labelled: Stage 1 runs arms **T-proxy** and **H-proxy** on Qwen3-0.6B's embeddings and hidden states. Stage 2 runs **T-9B** and **H-9B** on Bonsai-9B. A good H-proxy result is evidence that H-9B is worth testing, not evidence that Bonsai's representation works equally well; the 9B gets its own round-trip gate (B3b) before any 9B generator is trained.
- Arm S, learned semantic encoder (later, only if H beats T): a trained block encoder whose codes are not tied to token positions. Not built in this plan's first pass.

### 2.3 The concept decoder (codes to exact 9B token IDs)
- Parallel, not autoregressive: one non-causal transformer (about 4 layers, width 512) gets the block's full code stack, the last 8 tokens before the block, and cross-attention to the prompt features, and predicts all 32 token positions at once.
- It outputs exact 9B token IDs over a trimmed draft vocabulary (the 32K most frequent answer tokens, like our MTP draft vocab). A position whose best token is outside that vocabulary, or whose probability is below a threshold, ends the draft there; the verifier and MTP take over.
- Length and EOS: the plan generator predicts a block count (capped at 4 blocks, 128 tokens, ahead of the output) and the 6-bit EOS field above (position 0-31 in the last block, or 32 = no EOS in this plan). Inside the last block the decoder emits EOS like any token, and positions after it are padding; with "no EOS" all positions are real tokens.
- Re-planning context: the first plan conditions on the prompt features. Every re-plan (when the output nears the end of the plan, or after the plan has lost alignment) conditions on the prompt features plus the verifier's hidden states for the accepted answer prefix, which the 9B has already computed in its verify passes. The decoder of block b also sees the last 8 accepted tokens (or, for blocks not yet reached, the last 8 tokens of the plan's own block b-1).
- Block order (fixed): blocks are generated in sequence. For block b the generator predicts its full code stack (levels coarse to fine, all positions of a level in parallel), the decoder turns it into 32 tokens, and only then is block b+1 generated, conditioned on block b's decoded tokens. Parallelism is within a block, not across blocks. A 4-block plan therefore costs 4 x (4 level steps + 1 decode step) = 20 small sequential steps, which is what D0 times. Predicting all four stacks at once is not part of this plan.
- Information available at each step (the same in training and inference): verifier hidden states only for tokens the 9B has actually processed (the prompt and the verified accepted prefix); plan-decoded tokens that are not yet verified enter only as token IDs through the decoder's and generator's own embedding table, never as 9B hidden states, because at inference the 9B has not computed them.
- Numbers: treated as digit runs in text. The Qwen pre-tokenizer is expected to split digits one per token, but this is checked on the actual Bonsai tokenizer before Stage 1 (a short script over the gate sets reporting token boundaries inside numbers, names and code identifiers); span-type tagging uses those real boundaries.
- Names, numbers and code: concepts are not expected to carry exact strings. The decoder has a copy head over prompt tokens and the accepted answer prefix (a pointer to any of those positions), because names, numbers and identifiers usually come from the prompt; this is the direct lesson from PlanSpec's copied errors. Copying is never assumed to be possible: ordinary decoder generation is always available, and a learned gate chooses between them per position (section 2.4). Punctuation and code symbols are ordinary tokens at the finest level.
- Decode cost is part of the drafting cost: milliseconds per block on GPU (fp16, next to the 9B) and on CPU, measured in the pilot and in Stage 2.
- Round-trip test, a hard early gate before any generator is trained: encode the true block, decode it, and measure the exact-match prefix length against the true tokens, per arm and per span type. This is the representation ceiling.
- Two numbers are always reported side by side, so a good tokenizer is never mistaken for a good predictor: (a) exact-match prefix from **true codes** (representation ceiling), and (b) exact-match prefix from **predicted codes**, generator output decoded, before verifier acceptance (prediction capability). The gap between them says whether the bottleneck is the representation or the generator. Verifier acceptance (c) is then reported separately. If the median round-trip prefix is under 12 of 32 tokens for arm H, fix the tokenizer or decoder first; no generator is trained on a representation that fails it.

### 2.4 Training objectives

Tokenizer (encoder, residual quantiser, decoder), trained jointly as one autoencoder:
- Encoder: arm T, a 2-layer MLP over the pooled input embeddings of each level span; arm H, the same over the pooled hidden states. Output z_l for each level-l span, width 512.
- Residual quantiser: level 0 quantises z_0; level l quantises r_l = z_l minus the upsampled sum of all coarser quantised vectors. Straight-through gradients. Codebooks updated by exponential moving average (decay 0.99) with dead-code restarts (unused codes re-seeded from current encoder outputs); commitment loss 0.25 x ||r_l - stopgrad(q_l)||^2 per level. Codebook usage (perplexity per level) is logged; a level using under 25% of its codes is reported as collapsed.
- Main objective, token reconstruction: cross-entropy of the decoder's 32 token predictions against the true block, given the code stack and context. This is what the representation is trained to preserve, because exact tokens are what the verifier accepts.
- Nested levels, trained jointly, not level by level: each step draws a cut level c (0-3) and decodes from levels 0..c only, with loss weight rising with c (for example 0.1, 0.2, 0.3, 1.0). Coarse prefixes stay useful as plans, and the full stack is optimised for exact tokens.
- Arm H only, auxiliary feature reconstruction: the summed quantised stack (width 512) goes through a learned linear up-projection to the verifier's hidden width (4,096 expected for the 9B, read from the GGUF before implementation; 1,024 for the Qwen3-0.6B proxy), and the loss is mean squared error against the RMS-normalised pooled hidden states (weight 0.1). Projecting up rather than projecting the target down keeps the target fixed, so the loss cannot be reduced by shrinking the target. It keeps codes tied to the verifier's representation rather than drifting to a pure token code.
- Masking: targets after the first EOS are padding with zero loss weight; the EOS itself is a target. Short final blocks are padded the same way. Targets outside the 32K draft vocabulary map to one "stop draft" class, trained like any token.
- Stop-draft semantics: "stop draft" (from that class, or from a position below the confidence threshold) ends the proposed draft at that position, never the answer. It is not a token of the 9B's vocabulary and can never be sent to the verifier or emitted as output. The verifier's own token at that position is produced as usual, and the next pass uses MTP or a re-anchored plan. Only EOS ends an answer, and only when the 9B itself produces it.
- Copy head (pointer-generator): the output per position is g x p_vocab + (1 - g) x p_copy, where p_copy is attention over prompt and accepted-prefix positions, summed over positions holding the same token. Supervision is the likelihood of the true token under this mixture, so every source position holding the true token counts and no hard pointer label is needed. When the true token is absent from the source, p_copy gives it zero mass, so the loss pushes g towards 1 (generation). Reported: how often the gate copies, and copy accuracy on names and numbers.

Plan generator (trained after the tokenizer is frozen and has passed the round-trip gate):
- Cross-entropy over the codes of each level given all coarser levels of the same blocks (teacher forcing on true codes), all positions of a level in parallel, conditioned on prompt features and, for re-plans, the accepted prefix, built exactly by the information rule above: in training, hidden states are given only for the prompt and the true tokens before the re-plan point (as the 9B would have verified them); tokens of earlier plan blocks after that point are given as token IDs only. No true hidden states of later, not-yet-verified tokens reach the generator or decoder.
- Cross-entropy for the block count.
- Scheduled exposure to its own coarse predictions (a fraction of steps feed predicted rather than true coarser codes), so fine levels learn to cope with coarse-level mistakes.

Inference-like context for later blocks (decoder and generator): at inference, block b sees either accepted tokens (real 9B output, possibly after a rejection and correction) or, for blocks not yet reached, the plan's own decoded block b-1. Training mixes these cases instead of always giving the true preceding tokens: about 50% true preceding tokens (the case where the previous block was fully accepted), about 30% the decoded output of predicted codes for block b-1 (plan-ahead case), and about 20% an imperfect prefix: the true tokens up to a random cut, then the decoder's own continuation (the case where the 9B rejected part of the previous block). Mix ratios are tuned on the pilot. Reported: exact-match prefix of block b split by which context it had, so degradation after the first imperfect block is visible.

Data split by prompt (no prompt in two splits); the gate items themselves are never in training data.

## 3. Modes under test

| Mode | What the plan does | Output vs plain decode | Rule that applies |
|---|---|---|---|
| L (lossless) | Plan is only a draft; 9B verifies greedily, accepts the longest matching prefix | Identical (exact, near-tie split reported) | Can become a default if faster |
| C (conditioned) | Plan is also put in the prompt (PlanSpec), then used as draft | Changes | Needs equal quality proven, and a worthwhile speedup |
| G (gated skip) | Plan spans accepted without verification except names, numbers, code | Changes, can be wrong silently | Research only, never default |

Draft alignment (L and C): a pointer tracks where the output is in the plan. After a mismatch, re-anchor by finding the last n output tokens (n = 3, then 2) in the plan, prompt-lookup style; if none, the plan stays inactive until the predictor re-plans.

## 4. How plan drafts and MTP work together

Terms used throughout: **k** is the number of proposed draft tokens in a pass. The verifier's own token (the last accepted one, fed in as the first column) is counted separately, so a pass has **k + 1 columns**.

Facts about the engine as it is (bonsai_serve.c on the integration branch): a decode pass runs at most TMAX = 4 columns, so k ≤ 3 today. MTP drafts come from the MTP head, which needs the 9B's hidden state at the column it drafts from; with MTP_PICK the head runs only for the column that gets accepted, inside the same pass. DeltaNet state rolls back through a ring of 5 per-column state slots (NRING 5).

Consequences, answering the review's questions:
- One source per pass, chosen before the pass. A plan prefix followed by MTP drafts in the same pass is not possible without extra work: MTP's draft after plan token j needs the 9B's hidden state at j, which only exists after that pass. A two-branch tree (plan branch and MTP branch in one pass) would need tree attention and per-branch DeltaNet states; that is a later option, not part of this plan.
- Takeover is immediate and free: when the verifier rejects a plan token, it emits its own token at that position, and the MTP head output at that accepted column (already computed in the pass) gives the next pass's drafts. Switching sources costs no extra 9B computation; it is a host-side choice.
- Verification rules stay the same for both: greedy exact match. Draft probabilities are used only to choose the source and the draft length: plan confidence from the decoder's per-position probability, MTP confidence from its existing acceptance EMA.
- Adaptive MTP stays exactly as it is and is the fallback. The selector is a host-level wrapper: if the plan is aligned and its expected accepted tokens per unit of verify time beat MTP's, the pass uses plan drafts (k chosen from the c(k) curve); otherwise it calls the existing ND-adapt path unchanged. With no plan the engine behaves exactly as today.
- Clean comparison on one verifier and one build: plan-only, MTP-only, hybrid.
- Engine work needed: a long-verify mode with KMAX = 32 drafts, so up to 33 columns per pass, built and measured in B0. Its column limit is a build constant reported with every result.

## 5. What gets skipped and how it is counted

Every run logs per pass: draft source (plan / MTP / none), k drafted, accepted, verify time, rollback time, and per token its span type (number, name, code, other).

- Verifier passes per output token (VPT): sequential 9B passes on the critical path. Plain = 1.0.
- Accepted tokens per pass: 1 + accepted drafts, with its full distribution, not only the mean.
- Verified columns per output token: all token-columns the 9B computed, rejected drafts included.
- Weight bytes read per output token.
- Wall time per output token, end to end, including predictor, concept decoding, hidden-state handling, re-planning, DeltaNet rollback, and extra prefill from a plan in the prompt (mode C). TTFT reported separately.
- Acceptance by span type, to see whether names and numbers fail as in PlanSpec.
- Useful work, not utilisation: GPU busy share and CPU load are logged, but only tokens per second at equal quality counts as a win.

Two kinds of result, always labelled:
- Verification ceiling: the plan is assumed free (cached in advance). Measures how much 9B work a plan of that quality can save. Never reported as an achievable speedup.
- Online result: the plan's generation cost is on the clock (predictor + decoder + any feature export, at its real placement). Only online results go into go/no-go gates for deployment.

Known Pascal numbers (to be replaced by B0): one 9B pass costs 17.8 ms at 1 column, 23.5 ms at 2, 32.3 ms at 3 (MTP probe 2026-12-07). Agent-mode GEMM decode suggests about 47 ms for 8 columns and 77 ms for 16 (an estimate from 170 and 207 tok/s; attention differs). Batched prefill floor is about 3.4 ms per token. Adaptive MTP runs at about 11-13 ms per token. So to beat it, a plan draft must average roughly 4 accepted tokens per pass at k=8 and 6-7 at k=16. Verification-only modes (L, C) cap at about 3.5x over MTP on this GPU even with perfect plans.

## 6. Baselines

All greedy, same prompts, same engine build, interleaved A/B with medians.

1. Plain decode (VPT 1.0).
2. Adaptive MTP, current default (ND adapt).
3. Prompt lookup / n-gram drafter over prompt and output (host-side; listed as missing in the llama-cpp-pascal study).
4. Small AR drafter plan: Bonsai-4B (or Qwen3-0.6B) writes the full answer first, used as plan. Tests whether NCM parallelism beats a cheap sequential plan.
5. The DFlash / NCM-style draft head from the DFlash thread, whichever wins there. A direct comparison requires the same verifier, tokenizer, prompt set and measurement conditions. Stage 1 can meet this (the DFlash thread also uses Qwen3-0.6B self-distilled data), if both are run on the same prompts. In Stage 2 it is direct only if a DFlash head is trained for the 9B; otherwise the comparison is labelled indirect.
6. Ceiling plans: the 27B's answer and a 9B sampled answer (temperature 0.7). Cached; verification ceiling only.

## 7. Quality gates

### 7.1 Lossless modes (L)
Exact / near-tie / genuine counts against plain decode on every prompt (near-tie = split at top-2 logit gap < 0.1). Genuine differences must be 0, or explained as kernel numerics with the fp32 reference. A near-tie is not assumed harmless: every near-tie answer goes through the same checks as a lossy mode (task score, and the blind comparison in 7.3 when it is a general prompt).

### 7.2 Lossy modes (C, G): task gates, all vs plain decode on the same build
- GSM8K-50: no more than 1 item below plain, and no below-plain result on the 2048-cap hard maths 30.
- Code-10: 10/10 (plain is 10/10).
- Names and numbers set (new, 40 prompts): answers that must copy figures, names or identifiers from the prompt. Copied-value errors must not exceed plain's.
- Exact / near-tie / genuine split still reported, so the user sees how much the text moves.

### 7.3 Lossy modes: general answer quality (new in v2)
- Set: the 60 general prompts plus 10 "wrong plan" prompts, where the plan given to mode C deliberately contradicts an instruction in the user's prompt (the answer must follow the user, not the plan).
- Blind pairwise comparison against plain decode: answers labelled A/B in random order, each pair judged twice with the order swapped; a pair counts as a win or loss only if both orders agree, otherwise a tie.
- Criteria, each judged separately: factual correctness, relevance to the question, completeness (including needed caveats), instruction following, and invented information (content not supported by the prompt or general knowledge).
- Judge: the local 27B as a screen, so no Claude usage is needed; plus a blind spot check by the user of 15 randomly chosen pairs. If the user's verdicts disagree with the 27B on more than 3 of 15, the 27B screen is not trusted and the user decides how to judge.
- Pass: on every criterion, losses minus wins at most 2 of 70; invented-information cases not above plain; all 10 wrong-plan prompts follow the user. Identical wording is not required; comparable quality is.
- If a lossy mode passes the small sets, confirm on a larger set (full GSM8K test, 1,319 items, several hours) before any default change, and only with the user's go.

## 8. Smallest viable predictor and compute

Stage 0, no training (decides whether to train at all):
- Log 9B plain greedy answers for the gate sets (GSM8K-50, hard 30, code-10, names-numbers 40, general 60, wrong-plan 10), plus the ceiling plans (27B answers, 9B sampled answers, 4B answers).
- Mode L acceptance is simulated offline on cloud CPU from text and the measured c(k) and rollback costs. Mode C needs real 9B runs with the plan in the prompt.
- Laptop cost: about 210 prompts x 4 sources, roughly 1-1.5 h with multi-agent decode, bundled through the coordinator.

Stage 1, cloud CPU pilot on a proxy (mirrors PlanSpec's scale, no laptop):
- Verifier proxy Qwen3-0.6B (reuse the DFlash thread's self-distilled data pipeline, not its head).
- Tokenizer (section 2) about 10-15M parameters, arms T and H; plan generator about 30-50M, cross-attending to the verifier's prompt hidden states, all positions of a level in parallel, coarse to fine; decoder about 10M.
- Data: a few thousand self-distilled answers (GSM8K train, short code, chat), about 1-2M tokens.
- Output: round-trip ceiling per proxy arm (T-proxy, H-proxy), acceptance and VPT vs baselines 3, 4 and 5, decode time. All Stage 1 numbers carry the "proxy" label.

Stage 2 prerequisite, hidden-state export test H0 (laptop, about 20 min, needs the user's go like any laptop run):
- Add an opt-in export to the engine (for example `BONSAI_EXPORT_LAYERS=l1,l2`): after the chosen layers, copy the residual stream of each column to pinned host memory as fp16, during prefill and decode.
- Measure on about 100 prompts: output with export on is bit-identical to export off (must be); extra time per prefill token and per decode token; MB per 1K tokens raw (estimate for a 4,096-wide model: 8 KB per token per layer) and pooled per level span (a 32-token mean is 32x smaller); PCIe copy time; write rate against the 86 MB/s HDD.
- Agreement with the reference: the same prompts through `ref_qwen35.py` (cosine per token and layer). If close, training features can be generated on Kaggle from the reference model instead of the laptop; if not (int8 activation drift), training data must come from our engine, which sets Stage 2's laptop time.
- H0 measures export for training data only. It does not prove the GPU-to-GPU path the deployed predictor would use; that is D0.

Stage 2 prerequisite, deployment feasibility D0 (before any 9B predictor is trained):
The engine is deliberately CUDA-free, so a predictor that trains on a Kaggle T4 is not thereby runnable on the 1060. Three routes:
- Route 1, inside our engine (recommended target): the predictor is built only from operations the engine already runs or nearly runs. The MTP layer is already a full transformer block in the engine (Q8_0 weights via q8prep/gemv8, attention, RMS norms, embedding, argmax), so the predictor and decoder are restricted to that block type: Q8_0 linear layers, RMS norm, SwiGLU, attention. New kernel work is limited to: non-causal attention within a block (no mask), cross-attention whose keys and values come from a projection of the 9B's hidden states, and multi-column linear layers for 32-128 positions (the current gemv8 path handles at most 4 columns; the prefill GEMM or the agent-mode GEMM decode is the model to follow). Hidden states are handed over on the GPU: during prefill and verify passes, the engine copies the chosen layer's residual columns into a predictor-owned VRAM buffer with the existing device copy kernel, so nothing crosses PCIe.
- Route 2, CPU: simplest to prototype (PyTorch CPU or a small C implementation). Prompt hidden states then cross PCIe (about 8 KB per token per layer for a 4,096-wide model, pooled on the GPU before transfer where possible). Its full cost (transfer, CPU compute, any effect on the 9B) is on the online clock, it must pass the co-run test, and it must respect the standing rule: no sustained CPU-heavy work until laptop thermals are understood. Running it needs the user's explicit approval as a CPU-only experiment.
- Route 3, a separate GPU runtime (for example PyTorch with CUDA beside our engine): not planned. It brings a second runtime, a CUDA context next to our raw-driver one (coexistence untested), extra VRAM and copies. Only if the user asks.

D0 steps (cloud work, then one short laptop check with the user's go):
1. Fix the predictor architecture to the route-1 op set before Stage 1 training, so the proxy pilot already trains the shape that would be deployed.
2. Quantisation check in the cloud: the Stage 1 proxy predictor and decoder evaluated with Q8_0 weights and int8 activations as the engine computes them. The gate is a relative degradation of at most 2% versus fp32 (not 2 percentage points) on each of: mean exact-match prefix from true codes, mean exact-match prefix from predicted codes, and mean accepted drafts per pass against the verifier. For example a 20.0-token prefix may drop to 19.6, not lower. Both fp32 and quantised values are reported. If it fails, route 1 needs higher-precision layers, which is reported.
3. Engine skeleton on the laptop (about 20 min): the predictor's shape with random weights inside the engine; measure milliseconds for the initial plan (prompt only, 4 blocks) and separately for a re-plan (prompt plus accepted prefix), VRAM, and that the 9B's output is bit-identical with the predictor running between passes. Check its outputs against a PyTorch reference with the same random weights (tolerance from step 2).
4. Co-run test: 9B decode with the predictor active (route 1 between passes; route 2 concurrently on CPU, if approved); the 9B's tok/s must not drop more than 2%, or the cost is counted online.
- Numeric budget, computed per answer from B0's costs and the observed acceptance and re-plan logs (proxy run in B3a, 27B ceiling run in B1a), not from a general timing target:
  - Hybrid time for an answer of N tokens: T_hybrid = T_plan_initial + R x T_replan + Σ over plan passes of [c(k_i + 1 columns) + rollback(k_i, reject position_i)] + Σ over MTP passes of their measured cost, where R is the observed number of re-plans, and c and rollback come from B0's table by draft length and rejection position (so the whole acceptance distribution counts, not its mean).
  - Baseline: T_MTP = N x the measured adaptive-MTP time per token on the same prompts.
  - Budget for the predictor: T_plan_initial + R x T_replan must be below T_MTP minus all verify, rollback and MTP time of the hybrid, i.e. T_hybrid < T_MTP, with at least the 1.15x margin that B4 requires. Plans abandoned early (re-plan after the first block) show up through R and are charged in full.
  - Reported per prompt set: the predictor time allowed by this budget, D0's measured initial-plan and re-plan times, and R per 100 tokens.
- Gate: Stage 2 training starts only if route 1's measured times fit that budget, or the user explicitly approves a CPU-only Stage 2.

Stage 2, Bonsai-9B (needs the user's go; the first real cost):
- Self-distilled 9B answers with pooled hidden states, about 2-5M tokens; a 1M-token run first (about 1.3 h at about 210 tok/s with 16 agents). Pooled features for 1M tokens are well under 1 GB.
- Round-trip gate B3b on T-9B and H-9B before training the 9B generator.
- Train on Kaggle T4 (PyTorch 2.15 dropped Pascal), in the route-1 shape; deploy via route 1 (about 60M parameters at Q8_0 is about 65 MB of VRAM beside the 9B's 2.8 GB).

## 9. Steps and go / no-go gates

- B0 (laptop, about 30 min, needs the long-verify mode built first): verify cost c(k) for k = 1, 2, 3, 4, 8, 12, 16, 32 on one sequence, for each k with full acceptance, rejection at the first draft, at the last draft, and at 3 positions between. DeltaNet rollback time is recorded separately from verification time, along with its VRAM: the ring needs one state slot per column (estimate for the 9B: tens of MiB per slot, so k=32 may need over 1 GB), so B0 is adaptive: it first records the largest ring that fits beside the 9B at the target context (that size, not 32, is the ring's limit), measures ring rollback up to that size, and measures "save state before the pass, re-run the accepted prefix on reject" for all k up to 32. The long-verify experiment never depends on allocating a 32-slot ring; above the feasible ring size, save-and-replay is the rollback used. The expected cost of a drafter is then computed from its observed acceptance distribution, not from one rollback point.
- B1 (Stage 0, mode L, simulated):
  - B1a verification ceiling: 27B cached plans as drafts, stacked with MTP in the hybrid selector. Go if the ceiling beats adaptive MTP by at least 1.3x on the gate sets combined. If below 1.15x, stop the lossless track: a 60M predictor will not plan better than the 27B. Mode C can still continue.
  - B1b deployment cost: time and compute for the 27B to produce those plans (on GPU it cannot share VRAM with the 9B; on CPU it runs about 2 tok/s). Expected to rule out the 27B as an online planner; recorded so the ceiling is not mistaken for an online result.
- B2 (Stage 0, mode C real runs): 27B plan in the 9B's prompt, including the wrong-plan prompts.
  - Go if all quality gates (7.2, 7.3) pass and acceptance rises enough to clear 1.3x as a verification ceiling.
  - If the 9B copies plan errors on the names and numbers set, keep the source-copy rule (names and numbers always verified, never taken from the plan) and the decoder's copy head as requirements.
- B3a (Stage 1 pilot, proxy; online numbers on the proxy): H-proxy round-trip median at least 12 of 32 tokens; the NCM plan reaches at least 70% of the small-AR-drafter plan's accepted tokens per pass at no more than 1/5 of its drafting time (predictor plus decoder); and it beats the DFlash head on tokens per pass at k of 16 or more under the same conditions (baseline 5). T-proxy is reported beside H-proxy. If these fail, stop and report: a cheap sequential plan or the DFlash head is enough. Passing B3a says the approach is worth testing on the 9B; it does not validate the 9B's representation.
- H0 and D0 before Stage 2 (section 8). Stage 2 does not start unless export is bit-identical and D0's gate passes (or the user approves a CPU-only Stage 2).
- B3b (Stage 2, first step): T-9B and H-9B tokenizers trained on the 1M-token 9B data; H-9B round-trip median at least 12 of 32 tokens, otherwise stop before training the 9B generator.
- B4 (Stage 2 on the 9B, online numbers only): default candidate only if mode L gives at least 1.15x end-to-end over adaptive MTP with identical output (hybrid vs MTP-only, same verifier). Mode C only if all lossy gates pass and the speedup is at least 1.3x. Mode G stays a measured curiosity unless the user decides otherwise.
- After B4, if it works: feed the result into adaptive routing (cheap path for easy prompts), with this run's per-prompt data as the router's training signal.

## 10. Later, not part of this plan

Shared concept-and-token trunk (user idea, 2026-12-12): one shared Bonsai representation with a concept head (long-horizon concepts and answer structure, in parallel), a token head (precise next tokens, MTP), and an adaptive controller that chooses how much sequential computation is needed. Possibly more efficient than a separate predictor feeding the LLM. Decided only after B4 shows concept predictions are worth having; PlanSpec v2's single-network proof of concept is the reference to read first.

## 11. Reporting

Lossless (L) and conditioned (C) results are kept completely separate in every report: separate tables, separate gates, separate conclusions. A good C result is never used to imply that L works, or the other way round; G results are reported apart from both.

Each step writes a SUMMARY with: tokens per second (median of interleaved rounds), VPT, accepted tokens per pass (distribution), verified columns per token, verify and rollback time, TTFT, VRAM, acceptance by span type, exact / near-tie / genuine counts, quality gate results, and whether each number is a verification ceiling or online. Results go on a research branch in GeneralKnowledge/1060 under `experiments/ncm_bridge/`; laptop runs are bundled through the coordinator.

## Implementation checks (user, 2026-12-12 15:36Z; v3.2 frozen, these do not reopen scope)
1. D0 timing covers the complete planning path end to end: all 20 sequential model steps plus codebook lookups, conditioning on prompt and prefix features, copy-head work and any data movement. Never a single-layer benchmark multiplied by 20.
2. Arm H normalisation: the pooled hidden-state target is RMS-normalised the same way (same layer, same pooling, same epsilon) in training and evaluation, and the convention is written into the code and SUMMARY. The up-projection reconstructs the summed quantised stack (all levels together), not each level separately.
3. B0 equal work accounting: the ring and save-and-replay are both charged their full costs: state save, state restore, replay of accepted columns, and any extra weight reads, plus the VRAM each uses. Compared per draft length and rejection position.

Start order when the prerequisites report back (1060 LLM work, MNCM Phase 1): B0 first (verification and rollback cost), then the gates in order.

## Changes in v3.2 (user review 2026-12-12 15:34Z; implementation clarifications only)
1. Arm H auxiliary loss: learned up-projection from width 512 to the verifier's hidden width, MSE against RMS-normalised pooled hidden states.
2. Blocks generated in sequence (code stack, decode, next block); 20 small sequential steps per 4-block plan.
3. "Stop draft" ends a draft, never the answer, and can never be emitted.
4. Information rule: 9B hidden states only for the prompt and verified tokens, in training and inference; unverified plan tokens enter as token IDs only.
5. B0 rollback adaptive: largest feasible ring recorded and used up to its size, save-and-replay measured for all k.
6. L, C and G results reported completely separately.

## Changes in v3.1 (user review 2026-12-12 15:32Z; scope frozen after this)
1. EOS field is 6 bits (0-31 position, 32 = no EOS within the plan's length cap); plan metadata 8 bits.
2. Round-trip reporting separates true-code prefix (representation ceiling) from predicted-code prefix (prediction capability), with verifier acceptance reported separately.
3. Later blocks trained on inference-like context: true, plan-decoded, and imperfect prefixes, with results split by context type.
4. D0 budget is a per-answer calculation from B0's cost table, the acceptance distribution and the re-plan count, with initial plan and re-plan timed separately.
5. The 2% quantisation gate is relative degradation on prefix lengths and accepted drafts per pass, fp32 and quantised both reported.

## Changes in v3 (user review 2026-12-12 15:15Z)
1. Section 8 D0: deployment feasibility gate on the CUDA-free 1060 (route 1 inside the engine using the MTP block's op set, recommended; route 2 CPU only with explicit approval; route 3 not planned), including the GPU-to-GPU hidden-state handover, a Q8_0 quantisation check, an engine skeleton timing and the co-run test.
2. Proxy vs real labelled: T-proxy / H-proxy in Stage 1, T-9B / H-9B in Stage 2; B3 split into B3a (proxy) and B3b (9B round-trip gate).
3. Section 2.4: training objectives (joint autoencoder with token cross-entropy, EMA residual quantiser with commitment loss and dead-code restarts, nested level cuts, feature reconstruction for arm H, EOS and padding masking, pointer-generator copy head with generation fallback, generator losses).
4. Smaller fixes: digit boundaries checked on the real tokenizer; copying never assumed; re-plans condition on the accepted prefix; k = draft tokens with k + 1 columns, TMAX 4 columns = 3 drafts, long-verify KMAX 32 drafts / 33 columns; DFlash comparison direct only under the same verifier, tokenizer, prompts and conditions; 180 bits per block (5.625 bits per token) plus metadata reported.

## Changes in v2 (user review 2026-12-12 15:06Z)
1. Section 2: what is quantised (arm T token embeddings, arm H 9B hidden states as primary, arm S later) and the concept decoder (parallel, exact 9B IDs, length/EOS, copy head for names and numbers, decode cost, round-trip test).
2. Verification ceiling vs online result defined (section 5); B1 split into B1a / B1b.
3. B0 measures full acceptance and several rejection positions, rollback time and VRAM separately, and costs drafters from their acceptance distribution.
4. Section 7.3: blind general-answer quality gate with wrong-plan prompts; near-ties checked, not assumed harmless.
5. Section 4: how plan and MTP drafts combine (one source per pass, free takeover, adaptive MTP unchanged as fallback, plan-only / MTP-only / hybrid).
6. H0 hidden-state export test as a Stage 2 prerequisite.
7. Section 10: shared concept/token trunk noted for later.
