"""System arm: Bonsai never works alone (user direction 2026-12-15: "the benchmarks should be unfair on our side").

Two helpers, both fair in the one sense that matters: nothing the GRADER knows ever reaches the model.
  1. A Python tool for every task. The model writes a ```python block and stops; the harness runs it in the sandbox
     and returns the output. Use: arithmetic, counting words, brute-forcing a logic grid, checking its own answer.
  2. A repair loop for code (MBPP+): syntax check, then the ONE visible example test from the prompt; on failure the
     error goes back and the model fixes it (up to REPAIRS times). The hidden EvalPlus tests are used only to grade.

Every round, tool call, error and token is recorded, so the cost of the help is part of the result.
"""
import ast
import re

import tasks

TOOL_ROUNDS = 4
REPAIRS = 3
OUT_LIMIT = 1500
import os
# Per-task policy v4 (2026-12-19, by mechanism, not picked from eval scores): the Python tool where answers can be
# computed or checked (ZebraLogic, MATH-500) and the prompt contract for multi-hop (HotpotQA: +11/-6 on core with the
# tool almost unused); no tool where it adds a fallible set-up step or burns a short budget (GSM8K -16 on core,
# TriviaQA 54 cut off writing code, MMLU-Pro truncation) or breaks format (IFEval). MBPP+ keeps its repair loop.
# CAP_NO_TOOL_TASKS overrides, e.g. "ifeval" reproduces v3.
NO_TOOL_TASKS = set(filter(None, os.environ.get(
    "CAP_NO_TOOL_TASKS", "ifeval,gsm8k,trivia,mmlupro_stem,mmlupro_know").split(",")))

CONTRACT = ("You can run Python 3 (standard library, numpy, sympy). To run code, write ONE ```python block that "
            "prints what you need, then stop and wait: the next message will contain its output. Use Python for "
            "every calculation, count, search or check instead of doing it in your head, and check your final "
            "answer with code where you can. If an approach is not working, try a different one. When you are sure, "
            "give the final answer exactly in the form the task asks for, without a Python block.")

IFEVAL_TAIL = ("\n\nWhen your response is ready, write a line containing only FINAL RESPONSE: and then the "
               "complete response that follows every instruction above.")

PY_BLOCK = re.compile(r"```(?:python|py)[ \t]*\n(.*?)```", re.S)


def is_final(name, text):
    """True when the reply holds the answer in the task's required form OUTSIDE any code block."""
    text = PY_BLOCK.sub("", text)
    if name == "gsm8k":
        return tasks.numeric_answer(text) is not None
    if name == "math500":
        return tasks.last_boxed(text) is not None
    if name.startswith("mmlupro"):
        return bool(tasks.MC_RE.findall(text))
    if name == "zebra":
        return bool(re.search(r"```json", text))
    if name == "ifeval":
        return "FINAL RESPONSE:" in text
    if name == "hotpot":
        return "Answer:" in text
    return not PY_BLOCK.search(text)       # trivia and anything else: final unless it asks to run code


def final_text(name, text):
    if name == "ifeval":
        return text.split("FINAL RESPONSE:", 1)[1].strip()
    return text


def tool_output(code):
    rc, out, err = tasks.exec_python(code, timeout=30)
    if rc is None:
        return f"Error: {err}. Make the code faster or smaller."
    msg = out.strip()
    if rc != 0:
        tail = "\n".join(err.strip().splitlines()[-6:])
        msg = (msg + "\n" if msg else "") + f"The code raised an error (exit {rc}):\n{tail}\nFix the code and run it again."
    elif not msg:
        msg = "(the code ran but printed nothing; print the values you need)"
    return msg[:OUT_LIMIT] + ("\n[output cut]" if len(msg) > OUT_LIMIT else "")


def visible_test_feedback(it, code):
    """Syntax check, then the example test shown in the prompt. Returns None when both pass."""
    try:
        ast.parse(code)
    except SyntaxError as e:
        return f"Your code has a syntax error: {e.msg} (line {e.lineno}). Fix it."
    imports = "\n".join(it.get("test_imports") or [])
    shown = it["test_list"][0]
    rc, out, err = tasks.exec_python(imports + "\n" + code + "\n\n" + shown + "\n", timeout=20)
    if rc is None:
        return f"Running the example test timed out ({err}). Make the function faster."
    if rc == 0:
        return None
    tail = "\n".join(err.strip().splitlines()[-6:])
    return f"Your function failed the example test:\n{shown}\n{tail}\nFix the function."


def solve(name, it, chat, max_tokens):
    """chat(messages, max_tokens) -> dict(content, reasoning, finish, completion_tokens, prompt_tokens).
    Returns the record fields for this item."""
    prompt = tasks.TASKS[name][0](it)
    trace, toks, ptoks, tools, repairs = [], 0, 0, 0, 0
    if name == "mbppplus":
        msgs = [{"role": "user", "content": prompt}]
        for rnd in range(REPAIRS + 1):
            r = chat(msgs, max_tokens)
            toks += r["completion_tokens"]
            ptoks += r["prompt_tokens"]
            trace.append({"role": "assistant", "content": r["content"], "finish": r["finish"]})
            fb = visible_test_feedback(it, tasks.extract_code(r["content"]))
            if fb is None or rnd == REPAIRS:
                break
            repairs += 1
            msgs += [{"role": "assistant", "content": r["content"]}, {"role": "user", "content": fb}]
            trace.append({"role": "harness", "content": fb})
        return {"text": r["content"], "finish": r["finish"], "completion_tokens": toks, "prompt_tokens": ptoks,
                "tool_calls": 0, "repairs": repairs, "trace": trace, "visible_pass": fb is None}
    if name in NO_TOOL_TASKS:
        r = chat([{"role": "user", "content": prompt}], max_tokens)
        return {"text": r["content"], "finish": r["finish"], "completion_tokens": r["completion_tokens"],
                "prompt_tokens": r["prompt_tokens"], "tool_calls": 0, "repairs": 0,
                "trace": [{"role": "assistant", "content": r["content"], "finish": r["finish"]}], "visible_pass": None}
    user = CONTRACT + "\n\n" + prompt + (IFEVAL_TAIL if name == "ifeval" else "")
    msgs = [{"role": "user", "content": user}]
    r = None
    for rnd in range(TOOL_ROUNDS + 1):
        r = chat(msgs, max_tokens)
        toks += r["completion_tokens"]
        ptoks += r["prompt_tokens"]
        text = r["content"]
        trace.append({"role": "assistant", "content": text, "finish": r["finish"]})
        code = PY_BLOCK.findall(text)
        # A reply that writes code AND states an answer has guessed the code's output (sys-dev 2026-12-16: GSM8K
        # 92.5 -> 45.0, all failures with no tool run). Run the code and let the model answer from the real output.
        if not code or r["finish"] == "length":
            break
        if rnd == TOOL_ROUNDS:
            break
        tools += 1
        out = tool_output(code[-1])
        trace.append({"role": "tool", "content": out})
        nudge = "" if rnd < TOOL_ROUNDS - 1 else "\nThis is your last tool result: give the final answer now."
        msgs += [{"role": "assistant", "content": text}, {"role": "user", "content": "Output:\n" + out + nudge}]
    text = r["content"]
    if name == "ifeval" and "FINAL RESPONSE:" not in text:
        text = PY_BLOCK.sub("", text).strip()
    return {"text": final_text(name, text) if is_final(name, text) else text, "finish": r["finish"],
            "completion_tokens": toks, "prompt_tokens": ptoks, "tool_calls": tools, "repairs": 0, "trace": trace,
            "visible_pass": None}
