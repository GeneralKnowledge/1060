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
for approval returns `needs_approval`; a person's yes covers that exact tool + arguments, once) -> duplicate
guard (an exact repeat of a completed non-retry-safe call returns the earlier result as `duplicate`) ->
execution (in-process with a timeout, or a script tool with fixed argv and JSON on stdin, so model text never
reaches a shell) -> structured result (status, output, error code / message / hint / retryable) -> audit.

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
| parallel | independent calls in one reply | three inspections at once |
| recovery | errors with hints | rate limit, archived channel, no match for a full name, out-of-range value |
| stateful | what earlier actions changed | undo, "the channel you just made", don't post twice |
| discovery | unfamiliar tools, tool search, missing skills | ISO-week rota tool; find_tools for polls; chess -> request_capability |
| permission | approvals and denials | approve a ban; declined delete; missing grant; read-only session |
| long_running | interruption + context loss | crash after N writes; a new session sees only the request + journal |

Metrics: task success, incorrect actions (forbidden executions, duplicates, retried denials), unnecessary calls,
argument validity, recovery rate, parallel rate, format errors, tokens (total and uncached prompt), time.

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
- Style: Stockfish's top 6 moves (multipv); a move within the style's tolerance of the best (90 cp for
  `pawns_and_traps`) gets a bonus for being a pawn move and for setting a trap; when the position is worse than
  -1.2 the style switches off and it plays the best move. A trap = a tempting reply (a capture, or a check) that
  is not the opponent's best and gains us at least 2 pawns; it is recorded, and if the opponent then plays it the
  result says `fell_into_trap`.
- Facts for the commentary: opening name and idea (46-line book, with notes on famous trap openings), the
  opponent's move quality (best / good / inaccuracy / mistake / blunder, and the better move), the bot's move,
  why (style reasons, traps set, cost of style in centipawns), the expected line, the board, material, status.
- `demo_chess.py --url ...`: plays 8 moves against a greedy scripted opponent; the model writes each Discord
  message from the facts with a persona prompt.
- Open about the engine (user, 2026-12-12): the engine is how the bot plays without pushing chess through the
  LLM, not a hidden aid. Every new game returns a `disclosure` line, the persona prompt tells the model to say its
  moves come from Stockfish whenever it comes up, and the skill only plays its own games: there is no tool that
  analyses an outside position, so it cannot be used to cheat in someone else's game.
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

## Next (stage 3)

Improve what the 9B run shows is weak, cheapest first: tool contracts that accept what models naturally write
(`#general`), a runtime loop guard for repeated identical failures, prompt variants (fewer rules, examples), the
two-pass `strict` form if JSON beats native for the 9B. External sets (BFCL, ToolSandbox) wait for the user's
go-ahead on the download.
