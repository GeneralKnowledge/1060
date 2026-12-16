"""Pre-generated abilities for the simulated world (written by a person, origin core) and the data tools the
ability experiment needs. Each ability: a short purpose, a plain-language argument contract, examples, the tools
it uses, and what it does on failures."""
import json
import tempfile
from pathlib import Path

from manager import Ability, AbilityLibrary
from runtime import Tool, ToolError
import world as W

# ------------------------------------------------------------------ data the experiment adds to the world
RESULTS = [  # lab benchmark runs: config, tokens per second, average board power (W)
    ("9b-q2", 61.4, 52.0), ("9b-q2", 60.8, 51.0), ("9b-q2", 62.1, 53.0),
    ("9b-ptq1", 63.5, 47.0), ("9b-ptq1", 62.9, 46.0), ("9b-ptq1", 64.0, 48.0),
    ("9b-mtp", 92.6, 68.0), ("9b-mtp", 90.1, 70.0), ("9b-mtp", 91.4, 69.0),
    ("27b-q1", 17.8, 58.0), ("27b-q1", 18.3, 59.0), ("27b-q1", 17.5, 57.0),
]
WEEKS = ["2026-W51", "2026-W52", "2027-W01", "2027-W02"]
AWAY = {"m_1": ["2026-W52"], "m_2": ["2026-W51", "2026-W52"], "m_3": [], "m_4": ["2027-W01"], "m_5": ["2027-W02"],
        "m_6": WEEKS}


def results_csv():
    return "config,tok_s,watts\n" + "".join(f"{c},{t},{w}\n" for c, t, w in RESULTS)


def availability_csv():
    return "member_id,name,away_weeks\n" + "".join(
        f"{m},{W.BASE['members'][m]['name']},{' '.join(AWAY[m])}\n" for m in AWAY)


def lab_results(w):
    return {"csv": results_csv(), "rows": len(RESULTS)}


def member_availability(w):
    return {"csv": availability_csv()}


def python_run(w, code):
    """Model-written Python, in the sandbox only (experiments/agent/sandbox.py): results.csv and
    availability.csv are in its working folder; it has no network and nothing else of the machine."""
    import sandbox
    with tempfile.TemporaryDirectory() as d:
        Path(d, "results.csv").write_text(results_csv())
        Path(d, "availability.csv").write_text(availability_csv())
        Path(d, "main.py").write_text(code)
        try:
            rc, out = sandbox.run(d, ["main.py"], 15)
        except sandbox.SandboxUnavailable as e:
            raise ToolError("sandbox_unavailable", str(e)[:200], hint="Code cannot run here; work it out another way.")
    if rc != 0:
        raise ToolError("python_failed", out[-600:], hint="Fix the code and run it again.")
    return {"stdout": out[-3000:]}


def S(t, **k):
    return {"type": t, **k}


def obj(props, req=()):
    return {"type": "object", "properties": props, "required": list(req), "additionalProperties": False}


def data_tools():
    return [
        Tool("lab_results", "Benchmark runs of the lab's model configs as CSV (config, tok_s, watts).", obj({}),
             lab_results, returns="{csv, rows}", permissions=("lab.read",)),
        Tool("member_availability", "Which weeks each member is away, as CSV (member_id, name, away_weeks).", obj({}),
             member_availability, returns="{csv}", permissions=("community.read",)),
        Tool("python_run", "Run a short Python program in a sandbox and get what it prints. results.csv and "
             "availability.csv are in its folder. No network, no other files.",
             obj({"code": S("string", maxLength=6000, description="the whole program; print the answer")}, ["code"]),
             python_run, returns="{stdout}", permissions=("compute.run",), timeout_s=20),
    ]


# ------------------------------------------------------------------ ability helpers
def resolve_member(ctx, person):
    """Name -> one member id, or a question back to the model (never a guess)."""
    if person.startswith("m_"):
        return person, None
    try:
        hits = ctx.call("find_member", name=person)["matches"]
    except ToolError as e:
        if e.code != "no_match" or " " not in person.strip():
            raise
        hits = ctx.call("find_member", name=person.split()[0])["matches"]   # "Grace Hopper" is listed as Grace
    if len(hits) > 1:
        return None, {"status": "need_clarification",
                      "question": f"Which {person}? " + " or ".join(f"{h['name']} ({h['member_id']})" for h in hits)}
    return hits[0]["member_id"], None


def channel_name(c):
    return c.strip().lstrip("#").lower().replace(" ", "-")


def retry(fn, tries=3):
    for i in range(tries):
        try:
            return fn()
        except ToolError as e:
            if not e.retryable or i == tries - 1:
                raise


# ------------------------------------------------------------------ pre-generated abilities (workflows)
def lab_status(ctx, parts="all"):
    comps = ["gpu", "cpu", "ram", "disk", "services"] if parts == "all" else [parts]
    out = {}
    for c in comps:
        out.update(ctx.call("inspect_system", component=c))
    return out


def channel_setup(ctx, name, topic="", private=False, first_message=None, slowmode_seconds=None):
    name = channel_name(name)
    chans = {c["channel"]: c for c in ctx.call("list_channels")}
    created = False
    if name not in chans:
        ctx.call("create_channel", name=name, topic=topic, private=private)
        created = True
    elif chans[name]["archived"]:
        ctx.call("unarchive_channel", channel=name)
    out = {"channel": name, "created": created}
    if slowmode_seconds is not None:
        out["slowmode_s"] = ctx.call("set_slowmode", channel=name, seconds=slowmode_seconds)["slowmode_s"]
    if first_message:
        out["message_id"] = retry(lambda: ctx.call("post_message", channel=name, text=first_message))["message_id"]
    return out


def member_update(ctx, person, role=None, welcome_in=None):
    mid, ask = resolve_member(ctx, person)
    if ask:
        return ask
    out = {"member_id": mid}
    if role:
        out["roles"] = ctx.call("assign_role", member_id=mid, role=role)["roles"]
    if welcome_in:
        out["welcomed_in"] = retry(lambda: ctx.call("welcome_member", member_id=mid, channel=channel_name(welcome_in)))["channel"]
    return out


def memory_note(ctx, remember=None, recall=None, importance=3):
    out = {}
    if remember:
        out["stored"] = ctx.call("remember_event", summary=remember, importance=importance)["memory_id"]
    if recall:
        out["found"] = ctx.call("memory_recall", query=recall)["memories"]
    return out


def experiment_launch(ctx, config, minutes, announce_in=None, max_gpu_temp_c=None):
    gpu = ctx.call("inspect_system", component="gpu")["gpu"]
    if max_gpu_temp_c is not None and gpu["temp_c"] >= max_gpu_temp_c:
        return {"status": "not_started", "reason": f"GPU at {gpu['temp_c']} C, limit {max_gpu_temp_c} C"}
    run = retry(lambda: ctx.call("run_experiment", config=config, max_minutes=minutes))
    out = {"status": "started", "run_id": run["run_id"], "gpu_temp_c": gpu["temp_c"]}
    if announce_in:
        msg = f"Started {config} (run {run['run_id']}, up to {minutes} min)."
        out["announced_in"] = retry(lambda: ctx.call("post_message", channel=channel_name(announce_in), text=msg))["channel"]
    return out


def results_report(args, data):
    """Per config: mean tok/s, mean watts, mean tokens per joule; best by the chosen metric."""
    rows = [ln.split(",") for ln in data.strip().splitlines()[1:]]
    agg = {}
    for c, t, w in rows:
        a = agg.setdefault(c, [0, 0.0, 0.0, 0.0])
        a[0] += 1
        a[1] += float(t)
        a[2] += float(w)
        a[3] += float(t) / float(w)
    table = {c: {"runs": n, "tok_s": round(t / n, 2), "watts": round(w / n, 1), "tok_per_joule": round(j / n, 3)}
             for c, (n, t, w, j) in agg.items()}
    m = args.get("metric", "tok_per_joule")
    best = max(table, key=lambda c: table[c][m])
    return {"by_config": table, "best": best, "metric": m}


def rota_plan(ctx, rota, weeks, assign=True):
    """Fill the weeks with available members in turn (member id order, nobody twice while others are free)."""
    data = ctx.call("member_availability")["csv"]
    away = {}
    for ln in data.strip().splitlines()[1:]:
        mid, _name, wk = ln.split(",")
        away[mid] = set(wk.split())
    order = sorted(away)
    plan, used = {}, []
    for wk in weeks:
        free = [m for m in order if wk not in away[m]]
        if not free:
            plan[wk] = None
            continue
        pick = next((m for m in free if m not in used), None) or min(free, key=used.count)
        plan[wk] = pick
        used.append(pick)
    if assign:
        for wk, m in plan.items():
            if m:
                ctx.call("rota_assign", rota=rota, week=wk, member_id=m)
    return {"rota": rota, "plan": plan, "assigned": assign}


def announce(ctx, text, channels, remember=False):
    out = {"posted": []}
    for c in channels:
        out["posted"].append(retry(lambda c=c: ctx.call("post_message", channel=channel_name(c), text=text))["channel"])
    if remember:
        out["memory_id"] = ctx.call("remember_event", summary=f"Announced: {text}"[:300])["memory_id"]
    return out


def core_abilities():
    CH = S("string", maxLength=40, description="channel name, with or without #")
    return [
        Ability("lab_status", "Check the lab laptop: GPU (temperature, VRAM), CPU, RAM, disk and services in one go.",
                {"type": "object", "properties": {"parts": S("string", enum=["all", "gpu", "cpu", "ram", "disk", "services"],
                                                                      description="which part, or all")},
                 "required": [], "additionalProperties": False},
                "workflow", lab_status, uses=("inspect_system",), needs=("system.read",),
                examples=("is the GPU hot? -> lab_status(parts='gpu')",)),
        Ability("channel_setup", "Create or reuse a channel and set it up: topic, private, slow mode, first message.",
                {"type": "object", "properties": {"name": CH, "topic": S("string", maxLength=200, description="what it is for"),
                                                   "private": S("boolean", description="only invited members see it"),
                                                   "first_message": S("string", maxLength=1500, description="message to post"),
                                                   "slowmode_seconds": S("integer", minimum=0, maximum=21600,
                                                                         description="seconds between messages, 0 = off")},
                 "required": ["name"], "additionalProperties": False},
                "workflow", channel_setup, effect="external",
                uses=("list_channels", "create_channel", "unarchive_channel", "set_slowmode", "post_message"),
                needs=("community.read", "community.manage", "community.post"),
                examples=("slow mode 2 min in #research -> channel_setup(name='research', slowmode_seconds=120)",),
                recovery="Reuses an existing channel, unarchives if needed, retries a busy post."),
        Ability("member_update", "Do things for one member by name: give a role, welcome them in a channel.",
                {"type": "object", "properties": {"person": S("string", maxLength=60, description="the member's name"),
                                                   "role": S("string", enum=["member", "moderator", "researcher"],
                                                             description="role to give"),
                                                   "welcome_in": CH},
                 "required": ["person"], "additionalProperties": False},
                "workflow", member_update, effect="external",
                uses=("find_member", "assign_role", "welcome_member", "post_message"),
                needs=("community.read", "community.manage", "community.post"),
                examples=("make Linus a moderator -> member_update(person='Linus', role='moderator')",),
                recovery="Looks the name up itself; if two people match it asks which one instead of guessing."),
        Ability("memory_note", "Remember something for later, or look up what was remembered.",
                {"type": "object", "properties": {"remember": S("string", maxLength=300, description="what to store"),
                                                   "recall": S("string", maxLength=100, description="what to look up"),
                                                   "importance": S("integer", minimum=1, maximum=5, description="1-5")},
                 "required": [], "additionalProperties": False},
                "workflow", memory_note, effect="write", uses=("remember_event", "memory_recall"),
                needs=("memory.write", "memory.read")),
        Ability("experiment_launch", "Start a lab experiment, optionally only if the GPU is cool enough, and announce it.",
                {"type": "object", "properties": {"config": S("string", enum=["9b-mtp-quick", "27b-ctx-check", "kv8-quality"],
                                                              description="experiment config"),
                                                   "minutes": S("integer", minimum=1, maximum=120, description="time limit"),
                                                   "announce_in": CH,
                                                   "max_gpu_temp_c": S("integer", minimum=30, maximum=100,
                                                                       description="start only below this GPU temperature")},
                 "required": ["config", "minutes"], "additionalProperties": False},
                "workflow", experiment_launch, effect="external",
                uses=("inspect_system", "run_experiment", "post_message"), needs=("system.read", "lab.run", "community.post"),
                recovery="Retries a busy queue; reports not_started with the reason if the GPU is too hot."),
        Ability("results_report", "Summarise the lab's benchmark results per config (mean tok/s, watts, tokens per "
                "joule) and name the best config by a metric.",
                {"type": "object", "properties": {"metric": S("string", enum=["tok_per_joule", "tok_s", "watts"],
                                                              description="what 'best' means")},
                 "required": [], "additionalProperties": False},
                "script", results_report, needs=("lab.read",), data=lambda w: results_csv(),
                examples=("most efficient config -> results_report(metric='tok_per_joule')",)),
        Ability("rota_plan", "Plan a rota over several weeks with members who are not away, everyone in turn, and "
                "fill it in.",
                {"type": "object", "properties": {"rota": S("string", enum=["gpu-cleaning", "on-call", "coffee"],
                                                            description="which rota"),
                                                   "weeks": {"type": "array", "items": S("string", pattern=r"^\d{4}-W\d{2}$"),
                                                             "minItems": 1, "maxItems": 8,
                                                             "description": "ISO weeks, e.g. 2026-W51"},
                                                   "assign": S("boolean", description="fill the rota in (default true)")},
                 "required": ["rota", "weeks"], "additionalProperties": False},
                "workflow", rota_plan, effect="write", uses=("member_availability", "rota_assign"),
                needs=("community.read", "projects.write")),
        Ability("announce", "Post the same announcement in one or more channels, optionally remembering it.",
                {"type": "object", "properties": {"text": S("string", maxLength=1500, description="the announcement"),
                                                   "channels": {"type": "array", "items": S("string", maxLength=40),
                                                                "minItems": 1, "maxItems": 5, "description": "channel names"},
                                                   "remember": S("boolean", description="also store it in memory")},
                 "required": ["text", "channels"], "additionalProperties": False},
                "workflow", announce, effect="external", uses=("post_message", "remember_event"),
                needs=("community.post", "memory.write"), recovery="Retries a busy post."),
    ]


def all_tools():
    return {t.name: t for t in W.core_tools() + W.extra_tools() + data_tools()}


def library():
    lib = AbilityLibrary(tools=all_tools())
    for ab in core_abilities():
        lib.add(ab)
    return lib


ABILITY_NAMES = [a.name for a in core_abilities()]
GRANTS = W.ALL_GRANTS + ("lab.read", "compute.run")


def setup(reg, w, pol):
    """Scenario setup: data tools for the primitive mode, abilities for the ability mode (both registered; the
    scenario's tool list decides which the model sees)."""
    for t in data_tools():
        reg.register(t)
    lib = library()
    w.abilities = lib
    for ab in lib.available():
        reg.register(lib.as_tool(ab, w))


if __name__ == "__main__":
    print(json.dumps(results_report({"metric": "tok_per_joule"}, results_csv()), indent=1))
