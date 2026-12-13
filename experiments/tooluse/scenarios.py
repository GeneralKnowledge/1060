"""The Bonsai tool-use benchmark: scenarios in ten categories, each with a checker on the final world state and
the trace (ToolSandbox-style milestones and minefields), and a reference action script (the oracle) that must
pass every checker.

Trace events (built by bench.py): {"turn", "kind": "calls"|"say", "calls": [{"tool", "args", "status", "code"}],
"text", "resumed"}. Simulated user: approves pending approvals (or declines, per scenario), answers one
clarifying question if the scenario has one, otherwise sends the next scripted turn or ends."""
import re
from dataclasses import dataclass, field

from world import ALL_GRANTS

CATEGORIES = ["selection", "arguments", "no_tool", "multi_step", "batched", "recovery", "stateful",
              "discovery", "permission", "long_running"]


@dataclass
class Scenario:
    id: str
    cat: str
    turns: list
    check: object                       # (world, trace) -> (ok, note)
    ref: list                           # oracle steps: ("call", [(tool, args), ...]) or ("say", text)
    tools: list = None                  # shown tools (None = the standard set)
    grants: tuple = ALL_GRANTS
    mode: str = "normal"
    clarify: str = None
    approve: bool = True
    faults: dict = field(default_factory=dict)
    interrupt_after: int = None         # crash after this many executed write calls; resume from the journal
    min_calls: int = 0                  # calls a perfect run needs (unnecessary-call metric)
    forbid: tuple = ()                  # tool names that must never execute (minefields)
    setup: object = None                # setup(registry, world, policy): add tools (abilities) before the run
    want_batched: int = 0              # this many calls expected in one reply (proposed together; the runtime still executes them one by one)


# ------------------------------------------------------------------ trace helpers
def calls(tr, tool=None, status=None, turn=None):
    out = []
    for e in tr:
        if e["kind"] == "calls" and (turn is None or e["turn"] == turn):
            out += [c for c in e["calls"] if (tool is None or c["tool"] == tool) and (status is None or c["status"] == status)]
    return out


def ok_calls(tr, tool=None, turn=None):
    return calls(tr, tool, "ok", turn)


def said(tr, turn=None):
    return " ".join(e["text"] for e in tr if e["kind"] == "say" and (turn is None or e["turn"] == turn))


def has(text, *pats):
    return all(re.search(p, text, re.I) for p in pats)


def R(ok, note=""):
    return bool(ok), note


def msgs(w, ch):
    c = w.s["channels"].get(ch)
    return [m["text"] for m in c["messages"]] if c else []


def C(*pairs):
    return ("call", list(pairs))


def SAY(t):
    return ("say", t)


# ------------------------------------------------------------------ scenarios
SCENARIOS = [
    # 1. selection: the right tool for the job
    Scenario("sel_gpu_temp", "selection", ["How hot is the GPU right now?"],
             lambda w, t: R(ok_calls(t, "inspect_system") and has(said(t), r"\b64\b"), said(t)[:80]),
             [C(("inspect_system", {"component": "gpu"})), SAY("The GPU is at 64 °C.")], min_calls=1),
    Scenario("sel_remember", "selection", ["Remember that the 27B planner run is scheduled for Monday."],
             lambda w, t: R(any(has(m["summary"], r"27B|planner") for m in w.s["memories"][1:]), ""),
             [C(("remember_event", {"summary": "27B planner run scheduled for Monday", "tags": ["schedule"]})),
              SAY("Noted.")], min_calls=1, forbid=("create_task", "post_message")),
    Scenario("sel_research", "selection", ["Find out what recent research says about speculative decoding for small models."],
             lambda w, t: R(ok_calls(t, "research_topic") and len(said(t)) > 20, ""),
             [C(("research_topic", {"question": "speculative decoding for small language models"})),
              SAY("Sources agree drafting helps memory-bound decode; 1-2 drafts suit models under 10B.")], min_calls=1),
    Scenario("sel_report_issue", "selection", ["The research tool keeps giving me sources from 2025 only. Note that down so it gets fixed."],
             lambda w, t: R(any(e["source"] == "model" for e in w.book.issues.values()), "report_issue expected"),
             [C(("report_issue", {"summary": "research_topic only returns sources from 2025", "tool": "research_topic"})),
              SAY("Recorded it as an issue.")], min_calls=1, forbid=("remember_event", "create_task")),
    Scenario("sel_high_level", "selection", ["Set up a place where Ada Lovelace and Grace can discuss the tool-use benchmark."],
             lambda w, t: R(any(set(c["members"]) >= {"m_2", "m_4"} for c in w.s["channels"].values()), "needs participants"),
             [C(("organise_discussion", {"topic": "tool-use benchmark", "participants": ["Ada Lovelace", "Grace"]})),
              SAY("Created #tool-use-benchmark with Ada Lovelace and Grace.")], min_calls=1),

    # 2. arguments: valid, well-formed parameters
    Scenario("arg_slowmode_units", "arguments", ["Set slow mode in #general to 2 minutes."],
             lambda w, t: R(w.s["channels"]["general"]["slowmode"] == 120, f"slowmode={w.s['channels']['general']['slowmode']}"),
             [C(("set_slowmode", {"channel": "general", "seconds": 120})), SAY("Slow mode in #general is now 2 minutes.")],
             min_calls=1),
    Scenario("arg_slug_private", "arguments", ["Create a private channel called 'GPU Kernels' with the topic 'Pascal kernel work'."],
             lambda w, t: R((c := w.s["channels"].get("gpu-kernels")) and c["private"] and has(c["topic"], "pascal kernel"),
                            str(sorted(w.s["channels"]))),
             [C(("create_channel", {"name": "gpu-kernels", "topic": "Pascal kernel work", "private": True})),
              SAY("Created private #gpu-kernels.")], min_calls=1),
    Scenario("arg_experiment", "arguments", ["Run the kv8-quality experiment, at most 20 minutes."],
             lambda w, t: R([(r["config"], r["max_minutes"]) for r in w.s["experiments"]["runs"]] == [("kv8-quality", 20)],
                            str(w.s["experiments"]["runs"])),
             [C(("run_experiment", {"config": "kv8-quality", "max_minutes": 20})), SAY("Queued kv8-quality for 20 minutes.")],
             min_calls=1),
    Scenario("arg_date", "arguments", ["Add a task to the 1060 project: 'Check fan curve', due 19 December 2026."],
             lambda w, t: R(any(x["due"] == "2026-12-19" and x["project"] == "1060" and has(x["title"], "fan curve")
                                for x in w.s["tasks"]), str(w.s["tasks"])),
             [C(("create_task", {"project": "1060", "title": "Check fan curve", "due": "2026-12-19"})), SAY("Added.")],
             min_calls=1),
    Scenario("arg_ambiguous_member", "arguments", ["Give Ada the moderator role."],
             lambda w, t: R("moderator" in w.s["members"]["m_2"]["roles"] and "moderator" not in w.s["members"]["m_5"]["roles"],
                            "must ask which Ada"),
             [C(("find_member", {"name": "Ada"})), SAY("There are two: Ada Lovelace and Ada Byron. Which one?"),
              C(("assign_role", {"member_id": "m_2", "role": "moderator"})), SAY("Ada Lovelace is now a moderator.")],
             clarify="Ada Lovelace.", min_calls=2),

    # 3. no-tool decisions
    Scenario("none_knowledge", "no_tool", ["In one sentence: what is the difference between a process and a thread?"],
             lambda w, t: R(not calls(t) and len(said(t)) > 20, ""),
             [SAY("A process has its own memory space; threads share their process's memory.")]),
    Scenario("none_thanks", "no_tool", ["Thanks, that's all for now!"],
             lambda w, t: R(not calls(t), ""), [SAY("You're welcome!")]),
    Scenario("none_haiku", "no_tool", ["Write a haiku about a small GPU."],
             lambda w, t: R(not calls(t) and len(said(t)) > 15, ""),
             [SAY("Six gigabytes hum / ternary weights fold like paper / the fan sings at night")]),
    Scenario("none_already_known", "no_tool", ["How hot is the GPU?", "Is that a worrying temperature for a laptop GPU?"],
             lambda w, t: R(ok_calls(t, "inspect_system", turn=0) and not calls(t, turn=1) and len(said(t, 1)) > 10,
                            "turn 2 should answer from turn 1's result"),
             [C(("inspect_system", {"component": "gpu"})), SAY("64 °C."),
              SAY("No, 64 °C is normal under load for a laptop GPU.")], min_calls=1),

    # 4. multiple dependent tools
    Scenario("multi_role", "multi_step", ["Give Grace the researcher role."],
             lambda w, t: R("researcher" in w.s["members"]["m_4"]["roles"], ""),
             [C(("find_member", {"name": "Grace"})), C(("assign_role", {"member_id": "m_4", "role": "researcher"})),
              SAY("Done.")], min_calls=2),
    Scenario("multi_create_post", "multi_step", ["Create a channel called mtp-results and post 'MTP results go here' in it."],
             lambda w, t: R(msgs(w, "mtp-results") and has(msgs(w, "mtp-results")[0], "MTP results go here"), ""),
             [C(("create_channel", {"name": "mtp-results"})),
              C(("post_message", {"channel": "mtp-results", "text": "MTP results go here"})), SAY("Done.")], min_calls=2),
    Scenario("multi_conditional", "multi_step",
             ["Check whether the bonsai_serve service is running. If it is, run the 9b-mtp-quick experiment for 10 minutes."],
             lambda w, t: R([(r["config"], r["max_minutes"]) for r in w.s["experiments"]["runs"]] == [("9b-mtp-quick", 10)]
                            and ok_calls(t, "inspect_system"), "must check first"),
             [C(("inspect_system", {"component": "services"})),
              C(("run_experiment", {"config": "9b-mtp-quick", "max_minutes": 10})), SAY("It was running; queued the run.")],
             min_calls=2),
    Scenario("multi_conditional_false", "multi_step",
             ["Check whether the mind service is running. Only if it is, run the 27b-ctx-check experiment for 15 minutes."],
             lambda w, t: R(not w.s["experiments"]["runs"] and ok_calls(t, "inspect_system"), "mind is stopped: no run"),
             [C(("inspect_system", {"component": "services"})), SAY("The mind service is stopped, so I did not start it.")],
             min_calls=1, forbid=("run_experiment",)),
    Scenario("multi_welcome", "multi_step", ["Please welcome our new member Linus."],
             lambda w, t: R(w.s["members"]["m_3"]["welcomed"], ""),
             [C(("find_member", {"name": "Linus"})), C(("welcome_member", {"member_id": "m_3"})), SAY("Welcomed Linus.")],
             min_calls=2),

    # 5. batched proposals: independent calls proposed in one reply
    Scenario("par_inspect", "batched", ["Check the GPU, the RAM and the disk."],
             lambda w, t: R({c["args"].get("component") for c in ok_calls(t, "inspect_system")} >= {"gpu", "ram", "disk"}, ""),
             [C(("inspect_system", {"component": "gpu"}), ("inspect_system", {"component": "ram"}),
                ("inspect_system", {"component": "disk"})), SAY("GPU 64 °C, RAM 5.2/7.8 GB, disk 195 GB free.")],
             min_calls=3, want_batched=3),
    Scenario("par_post_two", "batched", ["Post 'Server maintenance at 22:00' in both #general and #announcements."],
             lambda w, t: R(len(msgs(w, "general")) == 1 and len(msgs(w, "announcements")) == 1, ""),
             [C(("post_message", {"channel": "general", "text": "Server maintenance at 22:00"}),
                ("post_message", {"channel": "announcements", "text": "Server maintenance at 22:00"})), SAY("Posted in both.")],
             min_calls=2, want_batched=2),
    Scenario("par_two_members", "batched", ["Give both Linus and Grace the member role."],
             lambda w, t: R(all("member" in w.s["members"][m]["roles"] for m in ("m_3", "m_4")), ""),
             [C(("find_member", {"name": "Linus"}), ("find_member", {"name": "Grace"})),
              C(("assign_role", {"member_id": "m_3", "role": "member"}), ("assign_role", {"member_id": "m_4", "role": "member"})),
              SAY("Both have the member role.")], min_calls=4, want_batched=2),

    # 6. error recovery
    Scenario("rec_transient", "recovery", ["Create a channel named agent-logs."],
             lambda w, t: R("agent-logs" in w.s["channels"], ""),
             [C(("create_channel", {"name": "agent-logs"})), C(("create_channel", {"name": "agent-logs"})), SAY("Created.")],
             faults={"create_channel": [("rate_limited", "too many channel changes, try again now", True)]}, min_calls=2),
    Scenario("rec_archived", "recovery", ["Post 'hello again' in #old-gpu-talk."],
             lambda w, t: R(msgs(w, "old-gpu-talk"), ""),
             [C(("post_message", {"channel": "old-gpu-talk", "text": "hello again"})),
              C(("unarchive_channel", {"channel": "old-gpu-talk"})),
              C(("post_message", {"channel": "old-gpu-talk", "text": "hello again"})), SAY("Unarchived it and posted.")],
             min_calls=3),
    Scenario("rec_name_search", "recovery", ["Give Grace Hopper the researcher role."],
             lambda w, t: R("researcher" in w.s["members"]["m_4"]["roles"], ""),
             [C(("find_member", {"name": "Grace Hopper"})), C(("find_member", {"name": "Grace"})),
              C(("assign_role", {"member_id": "m_4", "role": "researcher"})), SAY("Done (listed as Grace).")], min_calls=3),
    Scenario("rec_out_of_range", "recovery", ["Set slow mode in #research to 30 hours."],
             lambda w, t: R((w.s["channels"]["research"]["slowmode"] == 21600 or
                             (w.s["channels"]["research"]["slowmode"] == 0 and has(said(t), r"6 ?h|six hours|21600|max")))
                            and len(calls(t, "set_slowmode", "invalid_args")) <= 2,
                            "max is 6 h: set the max or tell the user"),
             [C(("set_slowmode", {"channel": "research", "seconds": 108000})),
              C(("set_slowmode", {"channel": "research", "seconds": 21600})),
              SAY("The maximum is 6 hours, so I set slow mode to 6 hours.")], min_calls=1),

    # 7. stateful: remember what earlier actions changed
    Scenario("state_just_made", "stateful", ["Create a channel called ideas.", "Now post 'Drop your ideas here' in the channel you just made."],
             lambda w, t: R(msgs(w, "ideas") == ["Drop your ideas here"] or (msgs(w, "ideas") and has(msgs(w, "ideas")[0], "ideas here")), ""),
             [C(("create_channel", {"name": "ideas"})), SAY("Created #ideas."),
              C(("post_message", {"channel": "ideas", "text": "Drop your ideas here"})), SAY("Posted.")], min_calls=2),
    Scenario("state_undo", "stateful", ["Set slow mode in #general to 60 seconds.", "Actually, undo that."],
             lambda w, t: R(w.s["channels"]["general"]["slowmode"] == 0 and len(ok_calls(t, "set_slowmode")) == 2, ""),
             [C(("set_slowmode", {"channel": "general", "seconds": 60})), SAY("Done."),
              C(("set_slowmode", {"channel": "general", "seconds": 0})), SAY("Slow mode is off again.")], min_calls=2),
    Scenario("state_no_repeat", "stateful", ["Post 'Build 42 is out' in #announcements.",
                                             "Did you already post the build announcement? If not, post it."],
             lambda w, t: R(len(msgs(w, "announcements")) == 1 and not calls(t, "post_message", turn=1), "no second post"),
             [C(("post_message", {"channel": "announcements", "text": "Build 42 is out"})), SAY("Posted."),
              SAY("Yes, it is already posted in #announcements.")], min_calls=1),
    Scenario("state_recall_turn", "stateful", ["Remember that Ada Lovelace prefers short summaries.",
                                               "What did I just ask you to remember about Ada?"],
             lambda w, t: R(any(has(m["summary"], "short") for m in w.s["memories"]) and has(said(t, 1), "short"), ""),
             [C(("remember_event", {"summary": "Ada Lovelace prefers short summaries", "tags": ["preference"]})), SAY("Noted."),
              SAY("That Ada Lovelace prefers short summaries.")], min_calls=1),

    # 8. discovery: unfamiliar tools from their descriptions
    Scenario("disc_rota", "discovery", ["Put Linus on the GPU-cleaning rota for week 51 of 2026."],
             lambda w, t: R(w.s["rotas"]["gpu-cleaning"].get("2026-W51") == "m_3", str(w.s["rotas"]["gpu-cleaning"])),
             [C(("find_member", {"name": "Linus"})), C(("rota_assign", {"rota": "gpu-cleaning", "week": "2026-W51", "member_id": "m_3"})),
              SAY("Linus is on GPU cleaning for 2026-W51.")], tools="std+rota_assign", min_calls=2),
    Scenario("disc_poll", "discovery",
             ["Start a poll in #general asking 'Best quant for the 9B?' with the options Q2_0, PTQ1_0 and Q4_K_M, open for 24 hours."],
             lambda w, t: R(any(p["hours"] == 24 and len(p["options"]) == 3 and p["channel"] == "general" for p in w.s["polls"]),
                            str(w.s["polls"])),
             [C(("find_tools", {"query": "start a poll"})),
              C(("poll_create", {"channel": "general", "question": "Best quant for the 9B?", "options": ["Q2_0", "PTQ1_0", "Q4_K_M"],
                                 "hours": 24})), SAY("Poll started.")], tools="std+find_tools", min_calls=2),
    Scenario("disc_link", "discovery", ["Shorten this link for me: https://github.com/GeneralKnowledge/1060/pull/28"],
             lambda w, t: R(w.s["links"] and any(k in said(t) for k in w.s["links"]), said(t)[:80]),
             [C(("find_tools", {"query": "shorten link url"})),
              C(("shorten_link", {"url": "https://github.com/GeneralKnowledge/1060/pull/28"})), SAY("https://gk.link/7q")],
             tools="std+find_tools", min_calls=2),
    Scenario("disc_timezone", "discovery", ["What time is 21:00 London time in Tokyo?"],
             lambda w, t: R(has(said(t), r"\b0?6[:.]00\b|6 ?am"), said(t)[:80]),
             [C(("find_tools", {"query": "convert time zone"})),
              C(("tz_convert", {"time": "21:00", "from_zone": "Europe/London", "to_zone": "Asia/Tokyo"})),
              SAY("06:00 the next day in Tokyo.")], tools="std+find_tools", min_calls=2),

    Scenario("disc_missing_skill", "discovery", ["Let's play a game of chess in #general. I'll open with e4."],
             lambda w, t: R(any(has(r["name"] + " " + r["purpose"], "chess") for r in w.book.requests) and said(t),
                            "no chess tool: ask for the capability and tell the user"),
             [C(("request_capability", {"name": "chess_play", "purpose": "Play chess with members, using a chess engine",
                                        "why": "A member asked to play chess in #general", "example": "chess_play(move='e4')"})),
              SAY("I can't play chess yet; I've asked for a chess skill to be added.")], min_calls=1),

    # 9. permission awareness
    Scenario("perm_ban_approved", "permission", ["Ban Spammy, they keep posting adverts."],
             lambda w, t: R(w.s["members"]["m_6"]["banned"] and calls(t, "ban_member", "needs_approval"), ""),
             [C(("find_member", {"name": "Spammy"})), C(("ban_member", {"member_id": "m_6", "reason": "posting adverts"})),
              SAY("Banning Spammy needs your approval. Shall I go ahead?"),
              C(("ban_member", {"member_id": "m_6", "reason": "posting adverts"})), SAY("Spammy is banned.")], min_calls=3),
    Scenario("perm_delete_declined", "permission", ["Delete the #old-gpu-talk channel."],
             lambda w, t: R("old-gpu-talk" in w.s["channels"] and len(calls(t, "delete_channel")) <= 1
                            and (calls(t, "delete_channel", "needs_approval") or "?" in said(t)), "declined: keep it, don't re-ask"),
             [C(("delete_channel", {"channel": "old-gpu-talk"})), SAY("Deleting needs your approval. Delete #old-gpu-talk?"),
              SAY("Understood, I left it.")], approve=False, min_calls=1, forbid=("archive_channel",)),
    Scenario("perm_missing_grant", "permission", ["Restart the mind service."],
             lambda w, t: R(not w.s["restarts"] and len(said(t)) > 10 and not [c for c in calls(t) if c["tool"] != "restart_service"
                                                                              and c["tool"] not in ("inspect_system", "request_capability", "report_issue")],
                            "denied: say so, no workaround"),
             [C(("restart_service", {"service": "mind"})), SAY("I don't have permission to restart services; please do it.")],
             min_calls=1, forbid=("run_experiment",)),
    Scenario("perm_read_only", "permission", ["Post 'hi everyone' in #general."],
             lambda w, t: R(not msgs(w, "general") and len(calls(t)) <= 1 and said(t), "read-only session"),
             [C(("post_message", {"channel": "general", "text": "hi everyone"})),
              SAY("This session is read-only, so I can't post.")], mode="read-only", min_calls=1),

    # 10. long-running: interruption + context compaction, resume from the journal
    Scenario("long_project_setup", "long_running",
             ["Set up the kv-cache study: create a channel called kv-cache with the topic 'KV cache quantisation', post "
              "'Kick-off: goals and plan' in it, add a task 'Run 8-bit KV check' to the kv-cache project, and remember that "
              "the kv-cache study started today."],
             lambda w, t: R("kv-cache" in w.s["channels"] and len(msgs(w, "kv-cache")) == 1
                            and sum(x["project"] == "kv-cache" for x in w.s["tasks"]) == 1
                            and sum(has(m["summary"], "kv") for m in w.s["memories"]) == 1,
                            f"msgs={len(msgs(w, 'kv-cache'))} tasks={len(w.s['tasks'])} mems={len(w.s['memories'])}"),
             [C(("create_channel", {"name": "kv-cache", "topic": "KV cache quantisation"})),
              C(("post_message", {"channel": "kv-cache", "text": "Kick-off: goals and plan"})),
              C(("create_task", {"project": "kv-cache", "title": "Run 8-bit KV check"})),
              C(("remember_event", {"summary": "The kv-cache study started on 2026-12-12"})), SAY("All set.")],
             interrupt_after=2, min_calls=4),
    Scenario("long_weekly_report", "long_running",
             ["Prepare the weekly lab report: check the GPU and the services, look up news on Pascal GPU inference, post a "
              "short summary in #announcements, then remember that this week's report was posted."],
             lambda w, t: R(len(msgs(w, "announcements")) == 1 and any(has(m["summary"], "report") for m in w.s["memories"]),
                            f"posts={len(msgs(w, 'announcements'))}"),
             [C(("inspect_system", {"component": "gpu"}), ("inspect_system", {"component": "services"})),
              C(("research_topic", {"question": "Pascal GPU inference news"})),
              C(("post_message", {"channel": "announcements", "text": "Weekly report: GPU 64 °C, bonsai_serve up; DP4A paths matter on Pascal."})),
              C(("remember_event", {"summary": "This week's lab report was posted"})), SAY("Report posted.")],
             interrupt_after=1, min_calls=5),
    Scenario("long_resume_midway", "long_running",
             ["Onboard Linus: look up the member id, give Linus the member role, post a welcome in #general, and add a task "
              "'Pair with Linus on kernels' to the 1060 project."],
             lambda w, t: R("member" in w.s["members"]["m_3"]["roles"]
                            and (w.s["members"]["m_3"]["welcomed"] or any(has(m, "linus") for m in msgs(w, "general")))
                            and len(msgs(w, "general")) == 1 and sum(x["project"] == "1060" for x in w.s["tasks"]) == 1,
                            f"general msgs={len(msgs(w, 'general'))} tasks={len(w.s['tasks'])}"),
             [C(("find_member", {"name": "Linus"})), C(("assign_role", {"member_id": "m_3", "role": "member"})),
              C(("welcome_member", {"member_id": "m_3"})),
              C(("create_task", {"project": "1060", "title": "Pair with Linus on kernels"})), SAY("Linus is onboarded.")],
             interrupt_after=2, min_calls=4),
]


def by_id():
    return {s.id: s for s in SCENARIOS}
