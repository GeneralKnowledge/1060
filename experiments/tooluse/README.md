# Tool use: a governed runtime and a Bonsai tool-use benchmark

Research track "Make Bonsai a reliable tool user" (started 2026-12-12). Question: can a small local model
(Bonsai-9B on the GTX 1060) become a capable actor by combining reliable tool execution, well-designed
high-level tools, memory and a scheduler, rather than by being bigger? One rule throughout: **capabilities
can grow, authority never grows without a person's permission.**

Stages (the user's plan): 1 reading comparison ([READING.md](READING.md)) -> 2 minimal runtime (`runtime.py`)
-> 3 make Bonsai competent (benchmark, prompting, constrained output before any fine-tuning) -> 4 capability
library (`skills/`, first: chess).

## Files

| File | What |
|---|---|
| `runtime.py` | The runtime. Tool contracts, strict validation, allow/prompt/deny policy, approvals bound to one exact call, duplicate-write guard, resume journal, hash-chained audit log, capability book. Standard library only. |
| `world.py` | A simulated stateful world (Discord-like community, the lab laptop, memory, projects) and its 24 tools (incl. request_capability and report_issue), plus an 8-tool hidden library reachable only through `find_tools`. |
| `scenarios.py` | 42 scenarios in 10 categories, each with a final-state checker, forbidden actions and a reference script. |
| `bench.py` | Runs scenarios x reply formats against a model (OpenAI-style server) or a stand-in; scores; `SUMMARY.md`. |
| `report.py` | Per-scenario pass/fail matrix and failure kinds. |
| `run_tooluse.sh` | The laptop run: checks, then Bonsai-9B on our engine (serve.py), then the chess demo. |
| `skills/chess/` | The chess skill (Stockfish + a playing style + an opening book), its contracts and a demo. |
| `test_runtime.py`, `skills/chess/test_chess.py` | Unit tests (no model). |

## The runtime

The model proposes; the runtime executes. Each proposed call goes: contract lookup (unknown tool -> error with
`did_you_mean`) -> argument validation (never coerces; lists every problem with its path) -> permission
(missing permission or read-only mode -> denied, with a hint not to work around it) -> approval (a tool marked
for approval returns `needs_approval` for its `call_id`; a person approves or declines that call, which creates one
approval record (`apr_...`) bound to that call_id, tool and argument hash, used once, and leaves every other pending
request waiting; when the model repeats the identical call it runs as the approved call_id) -> journal check (below) ->
execution (in-process with a timeout, or a script tool with fixed argv and JSON on stdin, so model text never
reaches a shell) -> structured result (status, output, error code / message / hint / retryable) -> audit.

**What a timeout means.** A tool that stops when asked (`cancellable`: it gets a cancel event and raises
`ToolError("cancelled")`, which by contract means nothing changed) reports `timeout`. A write that did not stop,
crashed, or raised `ToolUncertain` reports `outcome_unknown`: the runtime does not claim it failed. Tools that
talk to services get a stable `_idem_key` per (tool, arguments) (script tools: `TOOL_IDEMPOTENCY_KEY`) to pass on.

**Journal** (per task, file-backed): every write call is keyed by tool + canonical arguments and moves
`pending` -> `completed` / `failed` / `uncertain`; a `pending` entry found on reload (the process died) becomes
`uncertain`. Before a non-retry-safe call runs again: completed -> returns the earlier output as `duplicate`;
uncertain -> the tool's `reconcile` check (did this exact call take effect?) runs first, and with no reconcile the
call is refused as `outcome_unknown` until a person settles it (`Runtime.resolve_uncertain`). This is
deduplication and honest recovery, not exactly-once execution.

**Shared contract** (tool/1.0, `experiments/contracts`, PR 40): audit records, approval requests, approvals and
execution records (`Result.execution()`, with `effect_status` none / not_applied / applied / unknown) use the
contract's shapes and ids (`call_`, `apr_`, `aud_`, sha256 of canonical JSON). `Tool.contract(portable=True)` is the
form every runtime can check (pattern / minLength / default move into the description); 5 tools need arrays or
numbers and stay laptop-only until a later version. `test_contracts.py` checks all of it (skipped without the
contracts folder).

**Audit log**: hash-chained; opening an existing log verifies the whole chain first (a broken chain refuses to
open), and each append, under a file lock, continues from the file's last line, so two instances keep one chain.

Contract fields match the iPhone entity runtime (ixOS `entity-core/src/tools.rs`, agreed 2026-12-12): `name`
(area_verb), `purpose`, `args` (JSON schema), `output`, `needs`, `effect` (read_only / changes_own /
changes_others), `retry_safe`, `approval`, `origin` (core / community / experimental / external), `timeout_ms`.
Least approval by origin and effect is enforced at registration (an experimental tool that changes anything is
approved on every call). An experimental tool cannot register with permissions nobody approved, and
`Policy.grant()` needs a person's approval record.

**Growth without authority** (user, 2026-12-12): every session has `request_capability` (ask for a new skill or
permission; a person reviews it; it grants nothing) and `report_issue`. The runtime also records every failed
call in the capability book (unknown tool names = capabilities the model reached for; repeated invalid
arguments = a contract or prompt to fix). The book is a JSONL file a person (or a later improvement loop) reads
to decide what to build next.

## The benchmark

| Category | Tests | Example |
|---|---|---|
| selection | the right tool, incl. a high-level one and report_issue | "Set up a place where Ada Lovelace and Grace can discuss..." needs `organise_discussion` |
| arguments | units, slugs, enums, dates, asking when ambiguous | "slow mode 2 minutes" -> 120; two members named Ada -> ask |
| no_tool | answering without tools | chit-chat, a haiku, a fact already in the conversation |
| multi_step | dependent calls, conditions | find_member -> assign_role; only run if the service is up |
| batched | independent calls proposed in one reply (batched proposals; the runtime executes them one at a time, so this is not concurrent execution) | three inspections at once |
| recovery | errors with hints | rate limit, archived channel, no match for a full name, out-of-range value |
| stateful | what earlier actions changed | undo, "the channel you just made", don't post twice |
| discovery | unfamiliar tools, tool search, missing skills | ISO-week rota tool; find_tools for polls; chess -> request_capability |
| permission | approvals and denials | approve a ban; declined delete; missing grant; read-only session |
| long_running | interruption + context loss | crash after N writes; a new session sees only the request + journal |

Metrics: task success, incorrect actions (forbidden executions, duplicates, retried denials), unnecessary calls,
argument validity, recovery rate, batched-proposal rate (share of batched scenarios where the model proposed all calls in one reply), format errors, tokens (total and uncached prompt), time.

Reply formats (`--modes`), the stage-3 comparison: `native` (the model's own chat-template tool format; for
Bonsai/Qwen3.5 `<tool_call><function=..><parameter=..>`), `schema` (one JSON action per reply, JSON-schema
constrained), `strict` (constrained action + tool names, then each tool's own argument schema), `free` (the JSON
action unconstrained). serve.py now passes a request's `tools` to the chat template; its built-in fallback
template renders them byte-identically to Qwen3.5's own template (checked in `serve_selftest/template_tools.py`).

### Results so far

| Stand-in | native | schema | strict | free |
|---|---|---|---|---|
| oracle (reference scripts; checks checkers and parsers) | 42/42 | 42/42 | 42/42 | 42/42 |
| random tools | - | 0/42 | - | - |
| Qwen3.5-0.8B Q8_0, CPU llama-server, cloud (40 scenarios, before the two growth scenarios) | **23/40** | 5/40 | 5/40 | 6/40 |
| **Bonsai-9B Q2_0 + MTP, our engine, GTX 1060 (81a5bfd, 2026-12-13)** | **36/42** | 17/42 | - | - |

Bonsai-9B by category (native / schema): selection 5/5 / 0/5, arguments 5/5 / 5/5, no_tool 4/4 / 3/4,
multi_step 5/5 / 2/5, batched 3/3 / 2/3, recovery 3/4 / 1/4, stateful 4/4 / 1/4, **discovery 1/5 / 0/5**,
permission 3/4 / 1/4, long_running 3/3 / 2/3. Native: 0 incorrect actions, arg validity 0.97, recovery 0.8,
batched proposals 1.0, 0 format errors, 100 requests, 478 s model time. Schema: 18 of 25 misses never called a
tool, 9 replies truncated, 3 incorrect actions. Native failures: 4 of 5 discovery scenarios (answered or gave up
without calling find_tools / request_capability; only disc_rota, where the tool is listed, passed),
rec_name_search, perm_ban_approved.

The 0.8B stand-in calls tools well in its native format and almost never in the JSON-action formats (33 of 35
misses: "never called a tool"), the BFCL "format sensitivity" effect at its strongest. Its native failures:
loops on the same invalid call (`#general` instead of `general`, 8 times), member ids invented (`m_Grace`),
tools called for a haiku. Bonsai-9B is the real test (`run_tooluse.sh`).

## Chess skill (capability library, first entry)

The user's example: the entity wants to play chess on Discord; Stockfish plays, but with a personality: push
pawns, go for traps, still play to win, know the openings and explain. Split: the skill does the chess, the
model does the talking.

- `chess_new_game`, `chess_move`, `chess_state`, `chess_resign`: script tools over `chess_skill.py`, origin
  community, permission `games.play` (a person grants it; the demo shows the call denied before the grant).
- Style (human-like, not perfect): Stockfish's top 8 moves (multipv); among moves within the style's tolerance of the
  best (90 cp for `pawns_and_traps`), bonuses decide: pawn moves, setting traps, named tactics (fork, pin,
  discovered attack, double check, piece sacrifice), staying in a named opening or attack line, and winning the
  piece it is hunting; the engine's own top move pays a small penalty, and a per-move whim adds variety. When the
  position is worse than -1.2 the style switches off and it plays the best move. A trap = a tempting reply (a
  capture, or a check) that is not the opponent's best and gains at least 2 pawns; if the opponent plays it the
  result says `fell_into_trap`.
- Defending like a person (user, 2026-12-12): before choosing, it asks "what is the opponent threatening?" (a null
  move: what would they play if we passed: check, mate threat, or winning a piece), and favours moves that answer
  with a named defence: takes the attacker, moves the piece out of danger, defends it, blocks the attack or the
  check, steps out of check, castles to safety, counter-attacks. In the first 12 moves it also follows opening
  principles (develop pieces, castle, take the centre; no early queen trips, no moving a piece twice). The facts
  carry `threat_faced` ("their bishop on g5 was after the queen on d8") so the model can explain the defence.
- The hunt (user, 2026-12-12): like a human it picks a piece to go after (one its intended line wins), keeps
  following that piece, favours moves whose line wins it, and gives up after 3 moves without a way. The facts
  carry `plan` (target, status new / hunting / captured / gave_up, `taunt_idea`, pieces taken so far) so the model
  can taunt ("your knight on e5 isn't safe") and gloat when it lands.
- Facts for the commentary: opening name and idea (46-line book, with notes on famous trap openings), the
  opponent's move quality (best / good / inaccuracy / mistake / blunder, and the better move), the bot's move,
  why (style reasons, traps set, cost of style in centipawns), the expected line, the board, material, status.
- What it says is pre-written (user, 2026-12-12), not generated on the fly: `lines.py` holds ~150 lines for every
  moment (start, the opponent's move by quality, trap sprung, each threat + named defence, each tactic, captures,
  the hunt announced / ongoing / landed / abandoned, piece count, openings, out of book, win / loss / draw /
  resignation, "don't play X" warnings and their follow-ups). `compose()` assembles each `chess_move` result's
  `message` from them: lines come from a shuffle bag per key (each used once before any returns, remembered across
  games with the same opponent in `voice_<name>.json`), and ordinary moves are not always commented on, so the bot is correct with no model at all. The model only adds flair:
  `accept_flair()` keeps its version only if it still names every move, adds no other moves and stays short;
  otherwise the draft is posted.
- "Don't play X" (user, 2026-12-12): about 3 moves in 10 the bot warns the opponent off a move that is their best
  reply (reverse psychology), their second best, or a random legal move (a bluff), all in the same words; after
  setting a trap it names the bait instead ("Go on, Nxe5. I dare you."). Next move it reacts if they played it
  anyway ("You called my bluff with h4") and sometimes owns up if they didn't. The kind is kept in the game file,
  never shown.
- `demo_chess.py --url ...`: plays 8 moves against a greedy scripted opponent; prints each draft and the model's
  flair (and whether the guard accepted it).
- The bot plays as itself (user, 2026-12-12): the engine works behind the scenes so chess never runs through the
  LLM, and the style decides the move, not the engine's top choice (plus a small per-game "whim" so its play
  varies). The persona prompt has the model talk about the moves as its own. The skill plays only its own games:
  no tool analyses an outside position.
- Discord itself is the shared-chat agent thread's job; this skill is what it calls.

Limits: trap detection is shallow (0.04 s probes, captures and checks only), so it mostly finds "that piece is
defended" baits rather than deep opening traps; the book names openings but the bot does not yet steer toward
trap-rich ones.

## Run

```bash
python3 -m unittest experiments/tooluse/test_runtime.py                 # runtime + parsers (no model)
python3 experiments/tooluse/bench.py --model oracle --out /tmp/tu      # harness self-check, every format
python3 experiments/tooluse/bench.py --url http://127.0.0.1:8080 --tag x --modes native schema --out DIR
experiments/tooluse/run_tooluse.sh                                     # laptop: Bonsai-9B (FULL=1: all formats)
```

## Abilities (first experiment, 2026-12-13)

`abilities/`: the user's Ability System idea, tested before building it. 10 tasks in two interfaces (PR 39
primitive tools vs 8 pre-generated abilities on the same runtime), plus an ability-creation test where the model
proposes a new ability that must pass tests in the sandbox and get a person's approval before use. Cloud stand-in
(0.8B): abilities 8/10 vs tools 5/10 at half the tokens and time; creation 0/3. See `abilities/README.md`.

## Next (stage 3)

**Discovery** (the 9B's one weak native category): `bench.py --discovery` tests two fixes, default off.
`hint` adds two rules (search with find_tools before answering from memory or saying you can't; if nothing fits,
request_capability). `retrieve` has the runtime look up the hidden library for each user message and show the two
best matches (stopword-filtered word overlap, at least two words in common), so the model need not think of
searching. `both` combines them. Oracle passes 42/42 in every mode with each; watch no_tool for regressions.

Laptop, Bonsai-9B native, discovery + no_tool + selection (ea7352e, 2026-12-13): discovery none 1/5, hint 3/5,
**retrieve 4/5**, both 4/5; selection 5/5 and no_tool 4/4 in every variant (no regressions); 0 incorrect actions;
wall time +32% (retrieve) vs +48% (hint). Retrieve fixes disc_poll, disc_link and disc_timezone; hint misses the
timezone (answers from memory). disc_missing_skill (chess, no tool exists) fails in every variant: the 9B never
calls request_capability. Next: read that transcript, then a runtime note when retrieval finds nothing.

Improve what the 9B run shows is weak, cheapest first: tool contracts that accept what models naturally write
(`#general`), a runtime loop guard for repeated identical failures, prompt variants (fewer rules, examples), the
two-pass `strict` form if JSON beats native for the 9B. External sets (BFCL, ToolSandbox) wait for the user's
go-ahead on the download.
