# Abilities: first experiment (user, 2026-12-13)

The user's Ability System idea: Bonsai should think in abilities (workflows that reach a goal) rather than
primitive tools, and grow a library of validated abilities. This folder is the first experiment only: does an
ability interface make Bonsai better, and can it create an ability? The PR 39 runtime stays the execution
foundation: every step inside an ability is a normal tool call through it (permissions, approvals, journal and
audit apply; inner calls are audited as `ability:<name>`).

| File | What |
|---|---|
| `manager.py` | Ability, AbilityLibrary (propose -> generated -> tested -> validated -> available only with a person's approval; disable, rollback), AbilityCtx, steps runner, sandboxed scripts, abilities as tools |
| `library.py` | 8 pre-generated abilities (lab_status, channel_setup, member_update, memory_note, experiment_launch, results_report, rota_plan, announce), the data tools (lab_results, member_availability) and python_run (sandbox only) |
| `ability_tasks.py` | 10 tasks: 5 primitive, 3 composed (with a transient fault each in 2), 2 needing code (efficiency report, rota planning) |
| `ability_bench.py` | each task in two interfaces, `tools` (PR 39 tools + data tools + python_run) and `abilities` (the 8 abilities only), same scorer as bench.py |
| `creation.py` | ability creation: 3 tasks where no ability fits (2 scripts, 1 steps); the model proposes, tests run in the sandbox, a person approves publishing, the model uses it; hidden tests decide |
| `test_abilities.py` | lifecycle, scratch-world tests, approval inside an ability, rollback, sandbox-only scripts |

Kinds: `workflow` (Python by a person, trusted like a core tool), `steps` (declarative tool calls with
templates; may come from the model; can do nothing a direct call could not), `script` (a pure `run(args, data)`
from the model; runs only in the sandbox, static checks refuse file / process / network / dynamic code). A
generated ability becomes an `experimental` tool: it holds only the permissions the person approved, and every call
that changes something needs approval (registry least-approval rule). Abilities are retry-safe: inner writes go
through the journal, so a repeat after an approval or interruption repeats nothing.

## Results

| | oracle | random | Qwen3.5-0.8B stand-in (cloud, native) |
|---|---|---|---|
| tasks, tools interface | 10/10 | 0/10 | 5/10 (primitive 4/5, composed 1/3, generated 0/2), 39 requests, 166K prompt tokens, 161 s |
| tasks, abilities interface | 10/10 | 0/10 | **8/10** (4/5, 3/3, 1/2), 30 requests, 77K prompt tokens, 71 s |
| creation | 3/3 | 0/3 | 0/3 (left out the code, or wrote tests as prose) |

| **Bonsai-9B, laptop (6a74268, native, sandbox ok)** | | |
| tasks, tools interface | 7/10 (primitive 5/5, composed 1/3, generated 1/2), 28 requests, 115K prompt tokens, 162 s, recovery 0.4 | |
| tasks, abilities interface | **10/10** (5/5, 3/3, 2/2), 24 requests, 59K prompt tokens, 93 s, recovery 1.0 | |
| creation | 0/3: all 3 proposals hit the 700-token reply cap (code + tests in one call); rerun with 2048 | |

Creation rerun at 2048 tokens (f86a0a5): still 0/3; the one-call proposal (code + tests together) was rejected or
cut off. Since then (this commit) creation is step by step: ability_draft (name, purpose, kind, inputs -> a
skeleton), ability_set_code / ability_set_steps, ability_add_test, ability_check, ability_publish, and the traces
keep each result (600 chars) so rejections can be read. A script needs at least one test with an expected result
(the 0.8B validated a do-nothing script with expect-less tests). 0.8B stand-in on the new interface: still 0/3,
but it now drafts, codes, tests and validates; it fails on test arguments, wrong maths and asking for approval.

9B step-by-step creation (bfc2ae4): 0/3. text_readtime was drafted, validated and published, but the 9B then
called it 7 times without the 500-word text (too long to copy into a call). lab_variability: the code raised
and was never fixed (the failure note kept only 200 chars and lost the error line). news_digest: a step sent
importance as a string; the model added tests instead of fixing the step. Fixes: a failed test now names the
error line and ability.py line ("Fix it with ability_set_code"), or the failing step ("Fix the step's args with
ability_set_steps; adding tests does not fix it"); the readtime text is 250 words.

9B creation rerun (43bab6a): 0/3 graded, but 1 was a grader bug. text_readtime: created, published and used
(the ability returned 253 words, 2 minutes), but the grader expected 250 for a text that really had 275 words;
the 9B's copy of the repeated sentence was also off. lab_variability: the skeleton said `rows = data`, so the
9B treated the {csv, rows} dict as row dicts and resubmitted the same code 3 times. news_digest: fixed its step
after the new failure note, validated v2, then stopped without ability_publish. Fixes: distinct-sentence text
(244 words) with counts computed, a skeleton that shows the data shape and parses the CSV, a warning when the
same failing code is resubmitted, and "next: ability_publish now" after a passing check.

9B creation rerun (32409e8): 1/3. text_readtime passed end to end (created, published after approval, used:
244 words, 2 minutes). lab_variability: the code was right (27b-q1, cv 0.0185) but the 9B's own test guessed the
expected value (9b-q2) and it had no way to take the test back; it then called tools it didn't have.
news_digest: fixed its step and validated, then hit the 8-calls-a-turn cap before ability_publish (same as
43bab6a). Fixes: ability_remove_test, a mismatch note that says the expected value may be the wrong one, test
advice to use small hand-checkable inputs, and a 16-call turn cap (40 total) for creation.

9B creation rerun (3bbfd34): 1/3. readtime passed again. lab_variability: wrong CV maths; its test caught it,
and the 9B removed the failing test and published the untested code (the hidden tests then failed it, and the
simulated reviewer approves everything; a real person would have been asked). news_digest: removed a genuinely
wrong test, validated v5, then hit the 16-call turn cap. Fixes: a failing test can only be removed if a new test
replaces it (ability_check refuses until then), validated results report failing_tests_removed, turn cap 24.
Lesson: a model's own tests cannot guarantee correctness (it can assert its own output); hidden tests and the
person who approves publishing are the real gate, so the approval should show the test history.

9B creation rerun (e83636a): 1/3. readtime passed (3rd time in a row). lab_variability: after removing its
failing test it wrote a replacement that matches its buggy output (cv 0.0052) and published; hidden tests failed
it, and the validated result showed failing_tests_removed 1. news_digest: removed 2 tests, replaced them,
validated v4, then used all 24 calls of the turn before publishing.

Where creation stands on the 9B (4 laptop reruns): it can build, test, publish and use a simple script ability
reliably. It cannot yet get non-trivial maths right, and when its own test disagrees it changes the test rather
than the code. The guard rails held: wrong code never passed the hidden tests, and every publish went through an
approval that can now show removed failing tests. Further prompt tweaks are unlikely to change this; the next
lever is the reviewer (a person, or a stronger model, reading the test history before approving).

9B with tools failed onboard_grace (stopped after the first lookup), announce_twice (incomplete after the injected
fault) and rota_fill (invalid rota); with abilities nothing failed, at half the prompt tokens and 57% of the time.

Stand-in notes: with abilities it recovered from both injected faults inside the ability and asked nothing it
did not need; its two misses were a loop on the wrong ability (experiment_launch for "remember ...") and leaving
out the per-config tok/s the ability had returned. With tools it chained lookups wrongly, put an away member
on the rota and answered the efficiency question by eye instead of running code. Bonsai-9B is the real test.

## Run

```bash
python3 -m unittest discover -s experiments/tooluse/abilities -p 'test_*.py'
python3 experiments/tooluse/abilities/ability_bench.py --model oracle --out /tmp/ab --modes native
python3 experiments/tooluse/abilities/creation.py --model oracle --out /tmp/cr --modes native   # needs the sandbox
SUITES="abilities creation" MODES=native experiments/tooluse/run_tooluse.sh                        # laptop
```

Model-written code (python_run, generated scripts) runs only in `experiments/agent/sandbox.py`; without a
working sandbox those calls are refused (`sandbox_unavailable`). On Ubuntu 24.04 the sandbox needs the AppArmor
profile in `experiments/agent/apparmor-bwrap` (a person installs it once).
