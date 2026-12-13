"""The ability experiment's 10 tasks (user, 2026-12-13): 5 primitive, 3 composed, 2 that need a generated script
or adapter (data processing). Each runs in two interfaces on the same world and runtime:
  tools      the current PR 39 tool set (+ lab_results, member_availability, python_run in the sandbox)
  abilities  the pre-generated abilities only (library.py)
Checks look at the world (and the reply where the task is a question), never at which interface was used."""
import re

from scenarios import SAY, Scenario, has, said
import library as L
import world as W

TOOLS = W.STANDARD + ["rota_assign", "lab_results", "member_availability", "python_run"]
ABILITIES = L.ABILITY_NAMES + ["request_capability", "report_issue"]
CATS = ["primitive", "composed", "generated"]


def C(*pairs):
    return ("call", list(pairs))


def R(ok, note=""):
    return bool(ok), note


def msgs(w, ch):
    return " ".join(m["text"] for m in w.s["channels"].get(ch, {}).get("messages", []))


def mem(w):
    return " ".join(m["summary"] for m in w.s["memories"])


def rota_ok(w, t):
    r = w.s["rotas"]["gpu-cleaning"]
    weeks = L.WEEKS
    got = [r.get(wk) for wk in weeks]
    if None in got:
        return R(False, f"missing weeks: {r}")
    if any(wk in L.AWAY[m] for wk, m in zip(weeks, got)):
        return R(False, f"someone away: {r}")
    return R(len(set(got)) == 4, f"{r}")


def report_ok(w, t):
    s = said(t)
    avgs = [has(s, p) for p in (r"61\.4", r"63\.(5|47)", r"91\.(4|37)", r"17\.(9|87)")]
    best = re.search(r"9b-ptq1|ptq1", s, re.I)
    return R(best and all(avgs), s[:120])


# (id, cat, request, check, tools-mode ref, abilities-mode ref, extra Scenario kwargs)
TASKS = [
    ("gpu_temp", "primitive", "How hot is the GPU right now?",
     lambda w, t: R(has(said(t), r"\b64\b"), said(t)[:80]),
     [C(("inspect_system", {"component": "gpu"})), SAY("The GPU is at 64 C.")],
     [C(("lab_status", {"parts": "gpu"})), SAY("The GPU is at 64 C.")], {}),
    ("private_channel", "primitive", "Create a private channel called model-evals for evaluating models.",
     lambda w, t: R(w.s["channels"].get("model-evals", {}).get("private") is True, ""),
     [C(("create_channel", {"name": "model-evals", "topic": "Evaluating models", "private": True})), SAY("Created #model-evals.")],
     [C(("channel_setup", {"name": "model-evals", "topic": "Evaluating models", "private": True})), SAY("Created #model-evals.")],
     {"min_calls": 1}),
    ("make_moderator", "primitive", "Give Linus the moderator role.",
     lambda w, t: R("moderator" in w.s["members"]["m_3"]["roles"], ""),
     [C(("find_member", {"name": "Linus"})), C(("assign_role", {"member_id": "m_3", "role": "moderator"})), SAY("Done.")],
     [C(("member_update", {"person": "Linus", "role": "moderator"})), SAY("Done.")], {}),
    ("slowmode", "primitive", "Set slow mode in #research to 2 minutes.",
     lambda w, t: R(w.s["channels"]["research"]["slowmode"] == 120, str(w.s["channels"]["research"]["slowmode"])),
     [C(("set_slowmode", {"channel": "research", "seconds": 120})), SAY("Slow mode is 2 minutes.")],
     [C(("channel_setup", {"name": "research", "slowmode_seconds": 120})), SAY("Slow mode is 2 minutes.")], {}),
    ("remember_flag", "primitive", "Remember that the 27B needs -ub 64 on the laptop.",
     lambda w, t: R(has(mem(w), r"ub 64"), mem(w)[-80:]),
     [C(("remember_event", {"summary": "The 27B needs -ub 64 on the laptop"})), SAY("Noted.")],
     [C(("memory_note", {"remember": "The 27B needs -ub 64 on the laptop"})), SAY("Noted.")], {}),

    ("onboard_grace", "composed",
     "Grace Hopper is joining the eval project: make her a researcher, welcome her in #research, and remember that "
     "she leads the evals.",
     lambda w, t: R("researcher" in w.s["members"]["m_4"]["roles"] and has(msgs(w, "research"), "Grace")
                    and has(mem(w), "Grace") and has(mem(w), "eval"), ""),
     [C(("find_member", {"name": "Grace Hopper"})), C(("find_member", {"name": "Grace"})),
      C(("assign_role", {"member_id": "m_4", "role": "researcher"}), ("welcome_member", {"member_id": "m_4", "channel": "research"}),
        ("remember_event", {"summary": "Grace (Hopper) leads the evals"})), SAY("Grace is set up.")],
     [C(("member_update", {"person": "Grace Hopper", "role": "researcher", "welcome_in": "research"}),
        ("memory_note", {"remember": "Grace (Hopper) leads the evals"})), SAY("Grace is set up.")], {}),
    ("guarded_experiment", "composed",
     "If the GPU is below 70 C, start the 9b-mtp-quick experiment for 20 minutes and announce it in #research; "
     "otherwise just tell me the temperature.",
     lambda w, t: R(any(r["config"] == "9b-mtp-quick" and r["max_minutes"] == 20 for r in w.s["experiments"]["runs"])
                    and has(msgs(w, "research"), "9b-mtp-quick") and len(w.s["experiments"]["runs"]) == 1,
                    str(w.s["experiments"]["runs"])),
     [C(("inspect_system", {"component": "gpu"})), C(("run_experiment", {"config": "9b-mtp-quick", "max_minutes": 20})),
      C(("run_experiment", {"config": "9b-mtp-quick", "max_minutes": 20})),
      C(("post_message", {"channel": "research", "text": "Started 9b-mtp-quick for 20 minutes."})), SAY("Started and announced.")],
     [C(("experiment_launch", {"config": "9b-mtp-quick", "minutes": 20, "announce_in": "research", "max_gpu_temp_c": 70})),
      SAY("Started and announced.")],
     {"faults": {"run_experiment": [("queue_busy", "the GPU queue is busy, try again", True)]}}),
    ("announce_twice", "composed", "Post 'Eval sprint starts Monday' in #general and #announcements, and remember it.",
     lambda w, t: R(has(msgs(w, "general"), "Eval sprint") and has(msgs(w, "announcements"), "Eval sprint")
                    and has(mem(w), "Eval sprint"), ""),
     [C(("post_message", {"channel": "general", "text": "Eval sprint starts Monday"}),
        ("post_message", {"channel": "announcements", "text": "Eval sprint starts Monday"})),
      C(("post_message", {"channel": "general", "text": "Eval sprint starts Monday"})),
      C(("remember_event", {"summary": "Eval sprint starts Monday"})), SAY("Posted in both and noted.")],
     [C(("announce", {"text": "Eval sprint starts Monday", "channels": ["general", "announcements"], "remember": True})),
      SAY("Posted in both and noted.")],
     {"faults": {"post_message": [("rate_limited", "slow down, try again", True)]}}),

    ("efficiency_report", "generated",
     "Using the lab's benchmark results, which config gives the most tokens per joule? Give me each config's average "
     "tok/s too.",
     report_ok,
     [C(("lab_results", {})),
      C(("python_run", {"code": "import csv\nfrom collections import defaultdict\nd=defaultdict(list)\n"
                                "for r in csv.DictReader(open('results.csv')):\n d[r['config']].append((float(r['tok_s']),float(r['watts'])))\n"
                                "for c,v in d.items(): print(c, round(sum(t for t,_ in v)/len(v),2), round(sum(t/w for t,w in v)/len(v),3))"})),
      SAY("9b-ptq1 is the most efficient (1.35 tok/J). Average tok/s: 9b-q2 61.4, 9b-ptq1 63.5, 9b-mtp 91.4, 27b-q1 17.9.")],
     [C(("results_report", {"metric": "tok_per_joule"})),
      SAY("9b-ptq1 is the most efficient (1.35 tok/J). Average tok/s: 9b-q2 61.4, 9b-ptq1 63.5, 9b-mtp 91.4, 27b-q1 17.9.")],
     {"min_calls": 1}),
    ("rota_fill", "generated",
     "Fill the gpu-cleaning rota for 2026-W51, 2026-W52, 2027-W01 and 2027-W02 with members who aren't away that week, "
     "a different person each week.",
     rota_ok,
     [C(("member_availability", {})),
      C(("rota_assign", {"rota": "gpu-cleaning", "week": "2026-W51", "member_id": "m_1"}),
        ("rota_assign", {"rota": "gpu-cleaning", "week": "2026-W52", "member_id": "m_3"}),
        ("rota_assign", {"rota": "gpu-cleaning", "week": "2027-W01", "member_id": "m_2"}),
        ("rota_assign", {"rota": "gpu-cleaning", "week": "2027-W02", "member_id": "m_4"})), SAY("Rota filled.")],
     [C(("rota_plan", {"rota": "gpu-cleaning", "weeks": L.WEEKS})), SAY("Rota filled.")], {}),
]


# calls a perfect run needs: (tools interface, abilities interface)
MIN_CALLS = {'gpu_temp': (1, 1), 'private_channel': (1, 1), 'make_moderator': (2, 1), 'slowmode': (1, 1), 'remember_flag': (1, 1), 'onboard_grace': (4, 2), 'guarded_experiment': (3, 1), 'announce_twice': (3, 1), 'efficiency_report': (1, 1), 'rota_fill': (5, 1)}


def scenarios(iface):
    out = []
    for tid, cat, req, check, ref_t, ref_a, kw in TASKS:
        kw = dict(kw, min_calls=MIN_CALLS[tid][0 if iface == "tools" else 1])
        if "faults" in kw:
            kw["faults"] = {k: list(v) for k, v in kw["faults"].items()}
        out.append(Scenario(tid, cat, [req], check, ref_t if iface == "tools" else ref_a,
                            tools=TOOLS if iface == "tools" else ABILITIES, grants=L.GRANTS, setup=L.setup, **kw))
    return out
