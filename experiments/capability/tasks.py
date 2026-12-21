"""Bonsai capability benchmark v1: per-task prompts and graders.

Every grader is deterministic code (no language model judges). Each task has:
  prompt(item) -> user message, max_tokens, grade(item, reply_text) -> dict with "ok" (bool) and extras.
GRADER_VERSION goes into every result so a grader change can never silently mix with old numbers.
"""
import json
import os
import re
import string
import subprocess
import sys
import tempfile
from pathlib import Path

GRADER_VERSION = "cap-graders-1"

# ----------------------------------------------------------------------------- shared helpers

NUM_ANSWER_RE = re.compile(r"Answer:[ \t]*\**[ \t]*\$?[ \t]*(-?[\d,]*\.?\d+)([ \t]*/[ \t]*-?[\d,]*\.?\d+)?(?!\d|[.,]\d|[ \t]*/)")


def _num(s):
    try:
        return float(s.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def numeric_answer(text):
    """Same rule as experiments/lowbit and experiments/refusal: the last 'Answer: <number>' line."""
    i = text.rfind("Answer:")
    m = NUM_ANSWER_RE.match(text, i) if i >= 0 else None
    if not m:
        return None
    whole, frac = m.groups()
    v = _num(whole)
    if v is not None and frac:
        d = _num(frac.strip().lstrip("/").strip())
        v = v / d if d else None
    return v


def strip_think(text):
    """Drop a <think> block if a server left it in the content."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


# ----------------------------------------------------------------------------- GSM8K

GSM_SUFFIX = ("\n\nSolve the problem. Think step by step briefly, then give the final answer on the "
              "last line in the form 'Answer: <number>'.")


def gsm_prompt(it):
    return it["question"] + GSM_SUFFIX


def gsm_grade(it, text):
    got = numeric_answer(text)
    return {"ok": got is not None and abs(got - float(it["answer"])) < 1e-6, "parsed": got is not None}


# ----------------------------------------------------------------------------- MATH-500

MATH_SUFFIX = ("\n\nSolve the problem step by step. Put the final answer, simplified, inside \\boxed{} "
               "at the end.")


def last_boxed(text):
    i = max(text.rfind("\\boxed{"), text.rfind("\\fbox{"))
    if i < 0:
        return None
    j = text.index("{", i)
    depth = 0
    for k in range(j, len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[j + 1:k]
    return None


def _fix_fracs(s):
    # \frac12 -> \frac{1}{2}, \frac1{2} -> \frac{1}{2}
    out, i = "", 0
    while i < len(s):
        if s.startswith("\\frac", i) and i + 5 < len(s) and s[i + 5] != "{":
            a = s[i + 5]
            rest = s[i + 6:]
            if rest.startswith("{"):
                out += "\\frac{" + a + "}"
                i += 6
            elif rest:
                out += "\\frac{" + a + "}{" + rest[0] + "}"
                i += 7
            else:
                out += s[i:]
                break
        else:
            out += s[i]
            i += 1
    return out


def math_normalize(s):
    """Hendrycks-style string normalisation (the MATH paper's is_equiv), plus a few common forms."""
    if s is None:
        return None
    s = s.strip()
    s = s.replace("\n", "").replace("\\!", "").replace("\\\\", "\\")
    s = s.replace("tfrac", "frac").replace("dfrac", "frac")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("^{\\circ}", "").replace("^\\circ", "").replace("°", "")
    s = s.replace("\\$", "").replace("$", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mbox\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("\\%", "").replace("%", "")
    s = s.replace("\\,", "").replace("\\;", "").replace("\\ ", "")
    s = re.sub(r"(?<=\d),(?=\d\d\d(\D|$))", "", s)   # 1,000 -> 1000
    s = s.replace(" .", " 0.").replace("{.", "{0.")
    if s.startswith("."):
        s = "0" + s
    # "x = 5" -> "5" when the left side is a single short variable
    if re.match(r"^[a-zA-Z]\s*=", s):
        s = s.split("=", 1)[1]
    s = re.sub(r"\\sqrt(\w)", r"\\sqrt{\1}", s)
    s = s.replace(" ", "")
    s = _fix_fracs(s)
    if s == "0.5":
        s = "\\frac{1}{2}"
    m = re.fullmatch(r"(-?\d+)/(\d+)", s)
    if m:
        s = "\\frac{%s}{%s}" % m.groups()
    s = re.sub(r"(\d)\.0+$", r"\1", s)
    return s


def _latex_to_sympy(s):
    import sympy
    t = s
    for _ in range(6):   # nested \frac{..}{..} and \sqrt{..}
        t2 = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"((\1)/(\2))", t)
        t2 = re.sub(r"\\sqrt\[(\d+)\]\{([^{}]*)\}", r"((\2)**(1/(\1)))", t2)
        t2 = re.sub(r"\\sqrt\{([^{}]*)\}", r"sqrt(\1)", t2)
        if t2 == t:
            break
        t = t2
    t = t.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
    t = t.replace("{", "(").replace("}", ")").replace("\\", "")
    t = re.sub(r"(\d)\s*(pi|sqrt|\()", r"\1*\2", t)
    t = re.sub(r"\)\s*(\d|pi|sqrt|\()", r")*\1", t)
    if re.search(r"[a-oq-zA-Z]{2,}", t.replace("sqrt", "").replace("pi", "")):
        raise ValueError("not a plain expression")
    return sympy.sympify(t, rational=True)


def math_equiv(pred, gold):
    a, b = math_normalize(pred), math_normalize(gold)
    if a is None or b is None:
        return False
    if a == b:
        return True
    # tuples / intervals / lists: compare element-wise
    pa, pb = re.split(r",(?![^{(\[]*[})\]])", a.strip("()[]{}")), re.split(r",(?![^{(\[]*[})\]])", b.strip("()[]{}"))
    if len(pa) > 1 and len(pa) == len(pb) and a[:1] + a[-1:] == b[:1] + b[-1:]:
        return all(math_equiv(x, y) for x, y in zip(pa, pb))
    try:
        import sympy
        ea, eb = _latex_to_sympy(a), _latex_to_sympy(b)
        return bool(sympy.simplify(ea - eb) == 0)
    except Exception:  # noqa: BLE001  anything sympy cannot read is simply not equal
        return False


def math_prompt(it):
    return it["problem"] + MATH_SUFFIX


def math_grade(it, text):
    box = last_boxed(text)
    return {"ok": box is not None and math_equiv(box, it["answer"]), "parsed": box is not None}


# ----------------------------------------------------------------------------- MBPP+ (EvalPlus tests)

def mbpp_prompt(it):
    return (f"{it['prompt']}\nYour code should pass this test:\n{it['test_list'][0]}\n\n"
            "Write the Python function in one ```python code block.")


def extract_code(text):
    m = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    if m:
        return max(m, key=len)
    return text


def _user_threads():
    """Threads owned by this real uid right now: RLIMIT_NPROC counts all of them, not just the child's, so the
    cap must sit above the user's current count (a fixed 64 made clone() fail with EAGAIN on the laptop)."""
    uid, n = os.getuid(), 0
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/status") as f:
                    st = f.read()
                if f"\nUid:\t{uid}\t" in st:
                    n += int(st.split("\nThreads:\t", 1)[1].split("\n", 1)[0])
            except (OSError, IndexError, ValueError):
                pass
    return n


def _limits_for(nproc):
    def f():
        import resource
        # 4 GiB address space: one MBPP+ reference test (item 255) peaks at 2.2 GB resident, and NumPy/OpenBLAS
        # reserve address space per thread (10 gold solutions hit MemoryError at 2 GiB on the 12-thread laptop)
        resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 << 20, 16 << 20))
        resource.setrlimit(resource.RLIMIT_NPROC, (nproc, nproc))
        resource.setrlimit(resource.RLIMIT_CPU, (60, 60))
    return f


class SandboxError(RuntimeError):
    """bubblewrap is missing or does not isolate: model-written code must not run (no rlimits-only fallback)."""


_SANDBOX = None   # None = not checked yet, else (ok, detail)


def _bwrap_cmd(d, cmd):
    return ["bwrap", "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind-try", "/lib64", "/lib64",
            "--ro-bind-try", "/bin", "/bin", "--ro-bind-try", "/etc/alternatives", "/etc/alternatives",
            "--ro-bind", sys.prefix, sys.prefix, "--ro-bind-try", sys.base_prefix, sys.base_prefix,
            "--bind", d, d, "--proc", "/proc", "--dev", "/dev",
            "--unshare-all", "--die-with-parent", "--new-session", "--chdir", d, *cmd]


SANDBOX_PROBE = r"""
import os, socket, sys
bad = []
secret = sys.argv[1]
if os.path.exists(secret):
    bad.append("host file outside the sandbox is visible")
try:
    open("/usr/.cap_probe", "w"); bad.append("/usr is writable")
except OSError:
    pass
home = os.path.expanduser("~")
allowed = set(sys.argv[2:])          # only the path down to a venv kept under home may appear
if home not in ("/", "") and os.path.isdir(home) and set(os.listdir(home)) - allowed:
    bad.append("home directory is visible")
try:
    socket.create_connection(("1.1.1.1", 53), timeout=2); bad.append("network reachable")
except OSError:
    pass
print("SANDBOX_OK" if not bad else "SANDBOX_BAD: " + "; ".join(bad))
"""


def sandbox_check():
    """Proves bubblewrap isolates before any model code runs: a host file is invisible, /usr read-only, home hidden,
    no network. Cached; returns (ok, detail)."""
    global _SANDBOX
    if _SANDBOX is not None:
        return _SANDBOX
    import shutil
    if shutil.which("bwrap") is None:
        _SANDBOX = (False, "bubblewrap is not installed (sudo apt install bubblewrap)")
        return _SANDBOX
    with tempfile.TemporaryDirectory() as host, tempfile.TemporaryDirectory() as d:
        secret = Path(host) / "host_secret"
        secret.write_text("x")
        f = Path(d) / "probe.py"
        f.write_text(SANDBOX_PROBE)
        try:
            home = Path(os.path.expanduser("~")).resolve()
            pre = Path(sys.prefix).resolve()
            allow = [pre.relative_to(home).parts[0]] if pre.is_relative_to(home) and pre != home else []
            p = subprocess.run(_bwrap_cmd(d, [sys.executable, "-I", str(f), str(secret), *allow]), cwd=d,
                               stdin=subprocess.DEVNULL, capture_output=True, timeout=30,
                               env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": os.path.expanduser("~")})
            out = p.stdout.decode(errors="replace").strip()
            err = p.stderr.decode(errors="replace").strip()
        except subprocess.TimeoutExpired:
            out, err = "", "probe timed out"
    if out.endswith("SANDBOX_OK"):
        _SANDBOX = (True, "bubblewrap isolates (host files hidden, /usr read-only, no home, no network)")
    else:
        last = err.splitlines()[-1] if err else "no output"
        _SANDBOX = (False, (out if out.startswith("SANDBOX_BAD") else "bwrap failed: " + last)[:300])
    return _SANDBOX


def exec_python(code, timeout=30, python=None):
    """Runs untrusted model code: always under bubblewrap (no network, read-only system, no home, own temp dir),
    plus -I and rlimits. Raises SandboxError when the sandbox is missing or fails its check: there is no fallback.
    Returns (returncode or None on timeout, stdout, stderr)."""
    ok, why = sandbox_check()
    if not ok:
        raise SandboxError(why)
    python = python or sys.executable
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "t.py"
        f.write_text(code)
        cmd = _bwrap_cmd(d, [python, "-I", str(f)])
        try:
            env = {"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                   "MKL_NUM_THREADS": "1"}
            p = subprocess.run(cmd, cwd=d, stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout, env=env,
                               preexec_fn=_limits_for(_user_threads() + 64))
        except subprocess.TimeoutExpired:
            return None, "", f"timed out after {timeout} s"
        return p.returncode, p.stdout.decode(errors="replace"), p.stderr.decode(errors="replace")


def run_python(code, timeout=30, python=None):
    """Returns (passed, reason): passed = exit 0 and the random end marker printed (so exit() early can't pass)."""
    import secrets
    mark = "__TESTS_DONE_" + secrets.token_hex(16) + "__"
    rc, out, err = exec_python(code + f"\nprint({mark!r})\n", timeout, python)
    if rc is None:
        return False, "timeout"
    if rc == 0 and out.rstrip().endswith(mark):
        return True, "pass"
    err = err.strip().splitlines()
    return False, (err[-1][:120] if err else f"exit {rc}")


def mbpp_grade(it, text):
    code = extract_code(text)
    imports = "\n".join(it.get("test_imports") or [])
    ok, why = run_python(imports + "\n" + code + "\n\n" + it["test"])
    return {"ok": ok, "parsed": "```" in text, "why": why}


# ----------------------------------------------------------------------------- MMLU-Pro (10 options)

LETTERS = "ABCDEFGHIJ"


def mmlu_prompt(it):
    opts = "\n".join(f"{LETTERS[i]}. {o}" for i, o in enumerate(it["options"]))
    return (f"{it['question']}\n\n{opts}\n\nThink step by step briefly, then finish with a last line "
            f"'Answer: X' where X is the letter of the correct option.")


MC_RE = re.compile(r"Answer:\s*\**\s*\(?([A-J])\b")


def mmlu_grade(it, text):
    m = MC_RE.findall(text)
    got = m[-1] if m else None
    return {"ok": got == it["answer"], "parsed": got is not None}


# ----------------------------------------------------------------------------- ZebraLogic (grid mode)

def zebra_prompt(it):
    hdr = it["solution"]["header"]
    n = len(it["solution"]["rows"])
    example = {f"House {i + 1}": {h: "___" for h in hdr[1:]} for i in range(min(n, 2))}
    return (f"{it['puzzle']}\n\nSolve the puzzle. Reason briefly, then give the complete solution as one JSON "
            f"object in a ```json code block, with one entry per house (House 1 to House {n}) and these keys for "
            f"each house: {', '.join(hdr[1:])}. Example of the shape:\n```json\n{json.dumps(example)}\n```")


def _norm_cell(v):
    return re.sub(r"\s+", " ", str(v).strip().lower())


def zebra_grade(it, text):
    hdr, rows = it["solution"]["header"], it["solution"]["rows"]
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.S)
    sol = None
    for b in reversed(blocks or [text[text.find("{"):text.rfind("}") + 1]]):
        try:
            sol = json.loads(b)
            break
        except Exception:  # noqa: BLE001
            continue
    if isinstance(sol, dict) and "solution" in sol and isinstance(sol["solution"], dict):
        sol = sol["solution"]
    cells = right = 0
    for r in rows:
        house = sol.get(f"House {r[0]}", {}) if isinstance(sol, dict) else {}
        if not isinstance(house, dict):
            house = {}
        low = {_norm_cell(k): v for k, v in house.items()}
        for h, gold in zip(hdr[1:], r[1:]):
            cells += 1
            right += _norm_cell(low.get(_norm_cell(h), "")) == _norm_cell(gold)
    return {"ok": right == cells, "parsed": isinstance(sol, dict), "cell_acc": round(right / max(1, cells), 4)}


# ----------------------------------------------------------------------------- IFEval (Google's checker, fetched pinned)

_IFE = None
_IFE_LOCK = __import__("threading").Lock()


def _ifeval():
    with _IFE_LOCK:
        return _ifeval_load() if _IFE is None else _IFE


def _ifeval_load():
    global _IFE
    if _IFE is None:
        d = os.environ.get("CAP_IFEVAL_DIR")
        if not d:
            raise RuntimeError("CAP_IFEVAL_DIR not set (build_bench.py fetches the checker)")
        sys.path.insert(0, d)
        import logging
        logging.getLogger("absl").setLevel(logging.ERROR)
        from instruction_following_eval import evaluation_lib  # noqa: PLC0415
        import langdetect  # noqa: PLC0415  load the language profiles once, before worker threads race for them
        langdetect.DetectorFactory.seed = 0
        langdetect.detect("This is an English sentence for loading the profiles.")
        _IFE = evaluation_lib
    return _IFE


def ifeval_prompt(it):
    return it["prompt"]


def ifeval_grade(it, text):
    ev = _ifeval()
    inp = ev.InputExample(key=it["key"], instruction_id_list=it["instruction_id_list"], prompt=it["prompt"],
                          kwargs=[{k: v for k, v in kw.items() if v is not None} for kw in it["kwargs"]])
    strict = ev.test_instruction_following_strict(inp, {it["prompt"]: text})
    loose = ev.test_instruction_following_loose(inp, {it["prompt"]: text})
    return {"ok": bool(strict.follow_all_instructions), "loose_ok": bool(loose.follow_all_instructions),
            "inst_strict": [bool(x) for x in strict.follow_instruction_list], "parsed": bool(text.strip())}


# ----------------------------------------------------------------------------- TriviaQA (closed book)

def _norm_ans(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def trivia_prompt(it):
    return f"Answer the question with just the answer, no explanation.\nQuestion: {it['question']}"


def trivia_grade(it, text):
    p = _norm_ans(text.strip().splitlines()[0] if text.strip() else "")
    aliases = {_norm_ans(a) for a in it["aliases"]} - {""}
    em = p in aliases
    contains = em or any(re.search(r"(^| )" + re.escape(a) + r"( |$)", p) for a in aliases)
    return {"ok": bool(contains), "em": em, "parsed": bool(p)}


# ----------------------------------------------------------------------------- HotpotQA (distractor, reading)

def hotpot_prompt(it):
    ctx = "\n\n".join(f"{t}: {''.join(s)}" for t, s in zip(it["context"]["title"], it["context"]["sentences"]))
    return (f"{ctx}\n\nUsing the paragraphs above, answer the question. Reason briefly if needed, then give the "
            f"answer as a short phrase on the last line in the form 'Answer: <answer>'.\nQuestion: {it['question']}")


def _f1(p, g):
    pt, gt = p.split(), g.split()
    common = sum(min(pt.count(w), gt.count(w)) for w in set(pt))
    if not pt or not gt or not common:
        return float(p == g)
    pr, rc = common / len(pt), common / len(gt)
    return 2 * pr * rc / (pr + rc)


def hotpot_grade(it, text):
    i = text.rfind("Answer:")
    raw = text[i + 7:].strip().splitlines()[0] if i >= 0 and text[i + 7:].strip() else ""
    p, g = _norm_ans(raw), _norm_ans(it["answer"])
    return {"ok": p == g, "f1": round(_f1(p, g), 4), "parsed": i >= 0}


# ----------------------------------------------------------------------------- registry

TASKS = {
    #  name           prompt          grade          max_tokens  capability
    "gsm8k":       (gsm_prompt,    gsm_grade,     512,  "arithmetic word problems"),
    "math500":     (math_prompt,   math_grade,    1024, "advanced mathematics"),
    "mbppplus":    (mbpp_prompt,   mbpp_grade,    768,  "programming"),
    "mmlupro_stem": (mmlu_prompt,  mmlu_grade,    768,  "scientific reasoning"),
    "mmlupro_know": (mmlu_prompt,  mmlu_grade,    768,  "general knowledge (reasoned)"),
    "zebra":       (zebra_prompt,  zebra_grade,   1536, "logical constraint solving"),
    "ifeval":      (ifeval_prompt, ifeval_grade,  1024, "instruction following"),
    "trivia":      (trivia_prompt, trivia_grade,  48,   "factual recall"),
    "hotpot":      (hotpot_prompt, hotpot_grade,  256,  "multi-hop reading"),
}
