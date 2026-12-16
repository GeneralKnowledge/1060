# Stage 1: how others make models use tools, and what we take

Reading comparison for the tool-use track (thread "Make Bonsai a reliable tool user", 2026-12-12). Three
areas: models learning tool use, systems executing tools, and agents planning sequences of actions. Each entry
says what the work does, the one idea worth taking, and what does not fit a 9B model on a GTX 1060.
Sources were read from their papers and project pages; the two 2026 papers were checked on arXiv
([2610.04375](https://arxiv.org/abs/2610.04375), [2608.13574](https://arxiv.org/abs/2608.13574)).

## 1. Models learning tool use

| Work | What it does | Take | Leave |
|---|---|---|---|
| **Toolformer** (Schick et al., 2023) | The model samples API calls inside ordinary text; a call is kept as training data only if its result lowers the loss on the following tokens. Fine-tunes GPT-J 6.7B on calculator, QA, search, translation and calendar. | *When* to call can be learned from a utility signal: "did the result help?" That is the same signal our benchmark logs (unnecessary calls, no-tool cases), so our runs can become training data later. | Single inline calls, no multi-step, no state, no permissions. Fine-tuning comes last in our plan. |
| **Gorilla** (Patil et al., 2023-24) | LLaMA-7B fine-tuned on API documentation (APIBench) with retrieval-aware training: the right doc is in the prompt at training time, so at test time the model follows whatever the current doc says. AST matching to measure hallucinated APIs. | A growing tool library works if the model reads the *retrieved* contract rather than remembering APIs. Our `find_tools` (discovery category) is that pattern; AST-style argument checking is our validator. | The training set (cloud ML APIs) is not our domain. |
| **BFCL** (Patil et al., ICML 2025; V4) | The standard function-calling benchmark: simple, multiple (choose one of several), parallel, parallel-multiple, irrelevance (no tool should be called), live user-contributed functions, multi-turn with missing functions / missing parameters / long context; V4 adds agentic web search, memory and format sensitivity. AST and executable checking. | Category design. Ours map onto it: selection = simple/multiple, arguments, no-tool = irrelevance, parallel, multi-step = multi-turn base, ask-when-ambiguous = missing parameter, long-running = long context + memory. Its *format sensitivity* finding (scores move with the prompt/output format) is why our bench compares four reply formats. | Most cases are stateless single calls; it does not test permissions. Running it needs its dataset (a download, see below). |
| **ToolSandbox** (Apple, NAACL 2025 findings) | Python tools over a shared world state, so a tool's result depends on earlier actions (state dependency: e.g. turn on wifi before messaging). An LLM-simulated user; scoring by **milestones** (events that must happen, in order) and **minefields** (events that must not; any one zeroes the score). Categories include canonicalisation (dates, units) and insufficient information. Open 7B models scored far below API models; they often failed to call tools at all, and stronger models invented tools or arguments when the task was impossible. | Our world simulator, final-state checkers and `forbid` lists are this design at small scale. Canonicalisation (2 minutes -> 120 s, "19 December" -> 2026-12-19, "GPU Kernels" -> gpu-kernels) is in our arguments category. | The GPT-4o user simulator: we script the user (approves, declines, clarifies once) so runs are repeatable and free. |
| **Tool learning survey** (Qu et al., 2025) | Organises the field into task planning, tool selection, tool calling and response generation, and training-free (prompting, retrieval) vs tuning-based methods. | Confirms the order in the user's plan: prompting and constrained output first, retrieval of tool docs second, fine-tuning last. | - |

## 2. Executing tools

| Project | What it does | Take | Leave |
|---|---|---|---|
| **smolagents** (Hugging Face) | A small agent loop with two agent types: `ToolCallingAgent` (JSON calls) and `CodeAgent` (the model writes Python that calls tools, run in a restricted interpreter or a remote sandbox). Code actions can loop and branch, so fewer model turns (the CodeAct result). | The loop is small enough to own; we did not need a framework. Keep code actions as a *later* mode for the capability library (a reviewed script is a code action that became a tool). | Code actions are hard to validate and permission-check call by call, and a 9B model writes buggy code (our coding-agent tests: 0/2 on a 275-line edit). JSON calls with high-level tools give the same "fewer turns" win with validation intact. |
| **LangGraph** | Agents as graphs over typed state, with a checkpointer that saves state after each step, `interrupt()` for human approval, retry policies. | Persist progress per step and resume after a failure; approval as a pause in the workflow, not a prompt trick. Ours: the `Journal` (completed writes, file-backed) and `Approvals`. | The graph DSL. |
| **PydanticAI** | Tools are typed Python functions; the schema comes from the signature; validation errors go back to the model as a retry message; dependencies are injected through a run context. | Validation errors as data the model can act on (our `invalid_args` result with a hint); a context object for tool bodies (our `ctx`). | Pydantic itself: our validator is ~60 lines of standard library, so the runtime runs anywhere, including Python on the phone. |
| **OpenHands** | Software agent with an event stream of actions and observations, a sandboxed runtime (Docker), a security analyser and a confirmation mode for risky actions. | Every action and its observation as an event (our audit log); risk flags on actions decide confirmation. | Docker sandbox: too heavy for the laptop beside the 9B; our tools are scripts with fixed argv and JSON on stdin instead. |
| **n8n** | Workflow automation: nodes connect services, credentials are stored by the platform, an AI-agent node can call whole workflows as tools. | The user's "script and automation" idea in production: the model calls `organise_discussion`, the workflow holds the Discord details and the credentials. Credentials never enter the model's context. | A separate server; our capability library is Python scripts with contracts. |

## 3. Governance and the execution path (2026)

**Do Tool Calls Execute as Intended?** ([arXiv 2610.04375](https://arxiv.org/abs/2610.04375)). A call passes
several hops (harness, wrapper, shell, OS, the program's own parser) and any of them can change it: quotes
consumed, history expansion, truncation, argument count changes. In 47,828 production shell calls, 12% of calls
carrying code, escapes or long text were changed on the way, most with no error, and trace-based judging blamed
the model for 95% of failures where the path was at fault more than half the time. Their repair delivers the
call through a channel the faulty hop does not parse, or refuses it. **We take:** no shell in the runtime; the
validated argument dict is exactly what the tool receives (script tools get it as JSON on stdin, argv fixed at
registration; a unit test sends `$(rm -rf /)`, backticks and escapes and checks they arrive byte for byte);
permission rules evaluate the original call; the audit log stores the canonical arguments that executed. One
hop remains on our side: the native tool format sends every argument as text, so the parser converts by the
tool's schema only (an integer stays a string if the schema says string; `3.0` for an integer is reported, not
truncated). We also measure that hop: the bench compares the native format with JSON-schema forms.

**Agentao** ([arXiv 2608.13574](https://arxiv.org/abs/2608.13574)). A local-first runtime harness: model output
is a proposal; every call, including plugin and MCP tools, passes one permission engine with three outcomes
(allow / prompt / deny); layered policy (hard safety rules, deny rules, host rules, mode presets such as
read-only); scoped memory; an append-only redacted event timeline where every executed call has a permission
event, a start and an end. Its evaluation is case studies, not a benchmark. **We take:** one gate for every
tool tier, allow/prompt/deny, fail closed on unknown tools or missing permissions, named modes (read-only),
denials that tell the model not to work around them, decision-before-execution in the log. **We add:** a hash
chain on the log so an edited or dropped event is detectable, approvals bound to one exact call and usable
once, and experimental (self-written) tools that cannot register with permissions nobody approved.

## 4. What this means for our design

1. **The model proposes, the runtime executes** (Agentao, intent-execution paper). Implemented in
   `runtime.py`: contract -> validation -> permission -> approval -> duplicate guard -> execution -> structured
   result -> audit.
2. **Contracts carry the user's list**: purpose, required/optional arguments, returns, permissions, whether it
   changes anything (`effect`), whether a retry is safe (`idempotent`), whether a person must approve, tier
   (core / community / experimental / external).
3. **Failure is information** (PydanticAI, ToolSandbox): every failure returns a code, a message and a hint;
   the model can fix the argument, take the suggested step, ask, or stop. Recovery rate is a headline metric.
4. **Persistent state for multi-step work** (LangGraph): completed writes go to a journal; after an
   interruption a new session is shown the journal, and the runtime refuses an exact repeat of a non-retry-safe
   call (it returns the earlier result as `duplicate`).
5. **High-level tools over raw APIs** (n8n, the user's point 3): `organise_discussion` vs create + configure +
   post. The bench has a selection case where only the high-level tool can finish the task.
6. **Authority never grows silently**: grants change only through `Policy.grant()` with a person's approval
   record; experimental tools register only with approved permissions.
7. **Format matters** (BFCL V4 format sensitivity): compare the model's own chat-template tool format with
   JSON actions, constrained or not, and a two-pass form where each tool's own argument schema constrains the
   second pass. Prompting and constrained output before fine-tuning (survey, user's stage 3).

## 5. External benchmark data (needs the user's yes)

BFCL and ToolSandbox data are downloads (BFCL from the gorilla repo or the Hugging Face dataset; ToolSandbox
from apple/ToolSandbox on GitHub). Our own bench covers the same categories with our tools; the external sets
would give comparability with published numbers. Proposed: BFCL V3 non-live AST categories (simple, multiple,
parallel, irrelevance) first, a few hundred cases, run through the same `bench.py` model adapters.
