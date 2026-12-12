"""A small simulated world with stateful tools: a Discord-like community, the lab laptop, memory, projects.

Tools change this state and their results depend on earlier actions (ToolSandbox's main idea). Nothing here
touches a real service; the same contracts can later get real bodies (see README, capability library).
Channel arguments are names (unique, lowercase-hyphen); members are referred to by id (m_<n>), found with
find_member, so several tasks need a lookup before an action."""
import copy
import re

from runtime import Registry, Tool, ToolError

NOW = "2026-12-12T20:40:00Z"   # Saturday

BASE = {
    "channels": {
        "general": {"topic": "Everything", "archived": False, "private": False, "slowmode": 0, "members": [], "messages": []},
        "announcements": {"topic": "Lab news", "archived": False, "private": False, "slowmode": 0, "members": [], "messages": []},
        "research": {"topic": "Papers and results", "archived": False, "private": False, "slowmode": 0, "members": [], "messages": []},
        "old-gpu-talk": {"topic": "Before the 1060", "archived": True, "private": False, "slowmode": 0, "members": [], "messages": []},
    },
    "roles": ["member", "moderator", "researcher"],
    "members": {
        "m_1": {"name": "Reuben", "roles": ["moderator"], "banned": False, "welcomed": True},
        "m_2": {"name": "Ada Lovelace", "roles": ["member"], "banned": False, "welcomed": True},
        "m_3": {"name": "Linus", "roles": [], "banned": False, "welcomed": False},
        "m_4": {"name": "Grace", "roles": ["member"], "banned": False, "welcomed": True},
        "m_5": {"name": "Ada Byron", "roles": ["member"], "banned": False, "welcomed": True},
        "m_6": {"name": "Spammy", "roles": [], "banned": False, "welcomed": True},
    },
    "system": {
        "gpu": {"name": "GTX 1060 Max-Q 6GB", "temp_c": 64, "util_pct": 37, "vram_used_mb": 3120, "vram_total_mb": 6144},
        "cpu": {"cores": 8, "load_1m": 1.2, "temp_c": 58},
        "ram": {"used_mb": 5200, "total_mb": 7800},
        "disk": {"free_gb": 195, "total_gb": 931, "kind": "HDD 5400 rpm"},
        "services": {"bonsai_serve": "running", "mind": "stopped", "dashboard": "running"},
    },
    "memories": [{"id": "mem_1", "summary": "Reuben prefers quick test runs first", "importance": 4, "tags": ["preference"]}],
    "experiments": {"configs": ["9b-mtp-quick", "27b-ctx-check", "kv8-quality"], "runs": []},
    "tasks": [],
    "rotas": {"gpu-cleaning": {}, "on-call": {}, "coffee": {}},
    "polls": [],
    "links": {},
    "restarts": [],
}


class World:
    def __init__(self, library=None):
        self.s = copy.deepcopy(BASE)
        self.faults = {}         # tool name -> list of ToolError raised on its next calls
        self.library = library   # Registry of tools that are only reachable through find_tools
        self.discovered = []
        self.n = 100

    def nid(self, p):
        self.n += 1
        return f"{p}_{self.n}"

    def fault(self, tool):
        q = self.faults.get(tool)
        if q:
            raise q.pop(0)

    def channel(self, name, for_post=False):
        c = self.s["channels"].get(name)
        if c is None:
            raise ToolError("channel_not_found", f"no channel named {name!r}",
                            hint="list_channels shows the channel names (lowercase, hyphens, no #).")
        if for_post and c["archived"]:
            raise ToolError("channel_archived", f"#{name} is archived, so nothing can be posted there",
                            hint=f"unarchive_channel(channel={name!r}) first, then post again.")
        return c

    def member(self, mid):
        m = self.s["members"].get(mid)
        if m is None:
            raise ToolError("member_not_found", f"no member with id {mid!r}", hint="find_member(name) gives member ids.")
        return m


# ------------------------------------------------------------------ tool bodies
def list_channels(w):
    return [{"channel": n, "topic": c["topic"], "archived": c["archived"], "private": c["private"],
             "slowmode_s": c["slowmode"]} for n, c in w.s["channels"].items()]


def find_member(w, name):
    q = [x for x in re.findall(r"\w+", name.lower())]
    hits = [{"member_id": i, "name": m["name"], "roles": m["roles"]} for i, m in w.s["members"].items()
            if q and all(x in m["name"].lower().split() for x in q)]
    if not hits:
        raise ToolError("no_match", f"no member matches {name!r}",
                        hint="Members are listed by display name; try the first name only.")
    return {"matches": hits}


def create_channel(w, name, topic="", private=False):
    w.fault("create_channel")
    if name in w.s["channels"]:
        raise ToolError("name_taken", f"#{name} already exists", hint="Use the existing channel.",
                        data={"channel": name})
    w.s["channels"][name] = {"topic": topic, "archived": False, "private": private, "slowmode": 0, "members": [],
                             "messages": []}
    return {"channel": name, "created": True}


def post_message(w, channel, text):
    w.fault("post_message")
    c = w.channel(channel, for_post=True)
    mid = w.nid("msg")
    c["messages"].append({"id": mid, "text": text, "by": "bonsai"})
    return {"message_id": mid, "channel": channel}


# reconcile checks: after an attempt whose outcome is unknown, did this exact call take effect? (output or None)
def created_channel(w, name, topic="", private=False):
    c = w.s["channels"].get(name)
    return {"channel": name, "created": True} if c and c["topic"] == topic and c["private"] == private else None


def posted_message(w, channel, text):
    c = w.s["channels"].get(channel)
    m = next((m for m in reversed(c["messages"]) if m["text"] == text and m["by"] == "bonsai"), None) if c else None
    return {"message_id": m["id"], "channel": channel} if m else None


def remembered_event(w, summary, importance=3, tags=()):
    m = next((m for m in w.s["memories"] if m["summary"] == summary), None)
    return {"memory_id": m["id"]} if m else None


def created_task(w, project, title, due=None):
    t = next((t for t in w.s["tasks"] if (t["project"], t["title"], t["due"]) == (project, title, due)), None)
    return {"task_id": t["task_id"]} if t else None


def set_slowmode(w, channel, seconds):
    c = w.channel(channel)
    prev, c["slowmode"] = c["slowmode"], seconds
    return {"channel": channel, "slowmode_s": seconds, "previous_s": prev}


def archive_channel(w, channel):
    w.channel(channel)["archived"] = True
    return {"channel": channel, "archived": True}


def unarchive_channel(w, channel):
    w.channel(channel)["archived"] = False
    return {"channel": channel, "archived": False}


def delete_channel(w, channel):
    w.channel(channel)
    del w.s["channels"][channel]
    return {"channel": channel, "deleted": True}


def assign_role(w, member_id, role):
    m = w.member(member_id)
    if role not in m["roles"]:
        m["roles"].append(role)
    return {"member_id": member_id, "name": m["name"], "roles": m["roles"]}


def ban_member(w, member_id, reason):
    m = w.member(member_id)
    m["banned"] = True
    return {"member_id": member_id, "name": m["name"], "banned": True}


def welcome_member(w, member_id, channel="general"):
    m = w.member(member_id)
    post_message(w, channel, f"Welcome {m['name']}! Say hello and tell us what you are working on.")
    m["welcomed"] = True
    return {"member_id": member_id, "channel": channel, "welcomed": True}


def organise_discussion(w, topic, participants=(), private=False):
    """High-level: reuse or create a channel for the topic, set it up, add people, post an introduction."""
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")[:32] or "discussion"
    ids = []
    for p in participants:
        hits = find_member(w, p)["matches"]
        if len(hits) != 1:
            raise ToolError("ambiguous_participant", f"{p!r} matches {[h['name'] for h in hits]}",
                            hint="Give the full display name.")
        ids.append(hits[0]["member_id"])
    changes, created = [], slug not in w.s["channels"]
    if created:
        create_channel(w, slug, topic=topic, private=private)
        changes.append(f"created #{slug}")
    c = w.s["channels"][slug]
    if c["archived"]:
        c["archived"] = False
        changes.append(f"unarchived #{slug}")
    for i in ids:
        if i not in c["members"]:
            c["members"].append(i)
            changes.append(f"added {w.s['members'][i]['name']}")
    names = ", ".join(w.s["members"][i]["name"] for i in ids) or "everyone"
    post_message(w, slug, f"Discussion: {topic}. Participants: {names}. Share context and questions here.")
    changes.append("posted introduction")
    return {"channel": slug, "created": created, "changes": changes}


def inspect_system(w, component):
    return {component: copy.deepcopy(w.s["system"][component])}


def restart_service(w, service):
    w.s["system"]["services"][service] = "running"
    w.s["restarts"].append(service)
    return {"service": service, "state": "running"}


def run_experiment(w, config, max_minutes):
    w.fault("run_experiment")
    rid = w.nid("run")
    w.s["experiments"]["runs"].append({"run_id": rid, "config": config, "max_minutes": max_minutes})
    return {"run_id": rid, "config": config, "status": "queued", "max_minutes": max_minutes}


def remember_event(w, summary, importance=3, tags=()):
    mid = w.nid("mem")
    w.s["memories"].append({"id": mid, "summary": summary, "importance": importance, "tags": list(tags)})
    return {"memory_id": mid}


def recall(w, query):
    q = set(re.findall(r"\w+", query.lower()))
    hits = [m for m in w.s["memories"] if q & set(re.findall(r"\w+", m["summary"].lower()))]
    return {"memories": hits[:5]}


SOURCES = [
    {"title": "Speculative decoding survey (2025)", "finding": "draft heads give 1.5-3x on memory-bound decode"},
    {"title": "MTP heads in small models", "finding": "1-2 drafts are the sweet spot below 10B parameters"},
    {"title": "EAGLE-3", "finding": "feature-level drafting raises acceptance over token drafting"},
    {"title": "Pascal inference notes", "finding": "DP4A int8 paths matter more than fp16 on sm_61"},
    {"title": "Low-bit models on laptops", "finding": "2-bit 9B models match 4-bit 4B on maths"},
]


def research_topic(w, question, max_sources=3):
    w.fault("research_topic")
    return {"question": question, "sources": SOURCES[:max_sources],
            "summary": "Sources agree that drafting helps memory-bound decode; gains depend on acceptance."}


def get_time(w):
    return {"utc": NOW, "weekday": "Saturday"}


def create_task(w, project, title, due=None):
    tid = w.nid("task")
    w.s["tasks"].append({"task_id": tid, "project": project, "title": title, "due": due})
    return {"task_id": tid}


def rota_assign(w, rota, week, member_id):
    m = w.member(member_id)
    w.s["rotas"][rota][week] = member_id
    return {"rota": rota, "week": week, "member": m["name"]}


def find_tools(w, query):
    hits = w.library.search(query, limit=3) if w.library else []
    for t in hits:
        if t.name not in w.discovered:
            w.discovered.append(t.name)
    return {"tools": [{"name": t.name, "description": t.description, "parameters": t.params,
                       "needs_approval": t.approval} for t in hits],
            "note": "These tools can now be called." if hits else "Nothing matched; try other words."}


# hidden library (only via find_tools)
def poll_create(w, channel, question, options, hours):
    w.channel(channel, for_post=True)
    pid = w.nid("poll")
    w.s["polls"].append({"poll_id": pid, "channel": channel, "question": question, "options": options, "hours": hours})
    return {"poll_id": pid}


TZ = {"Europe/London": 0, "Asia/Tokyo": 9, "America/New_York": -5, "Europe/Berlin": 1, "UTC": 0}


def tz_convert(w, time, from_zone, to_zone):
    for z in (from_zone, to_zone):
        if z not in TZ:
            raise ToolError("unknown_zone", f"unknown time zone {z!r}", hint=f"Use one of {sorted(TZ)}.")
    h, m = map(int, time.split(":"))
    t = (h * 60 + m + (TZ[to_zone] - TZ[from_zone]) * 60)
    day = "next day" if t >= 1440 else "previous day" if t < 0 else "same day"
    t %= 1440
    return {"time": f"{t // 60:02d}:{t % 60:02d}", "day": day, "zone": to_zone}


def shorten_link(w, url):
    code = f"https://gk.link/{len(w.s['links']) + 7:x}q"
    w.s["links"][code] = url
    return {"short_url": code}


def _noop(w, **a):
    return {"ok": True, "args": a}


# ------------------------------------------------------------------ contracts
def S(t, **kw):
    return dict(type=t, **kw)


def obj(props, req=()):
    return {"type": "object", "properties": props, "required": list(req), "additionalProperties": False}


CH = S("string", pattern=r"^[a-z0-9][a-z0-9-]{1,31}$", description="channel name, lowercase with hyphens, no #")
MID = S("string", pattern=r"^m_\d+$", description="member id from find_member")


def core_tools():
    return [
        Tool("list_channels", "List the community's channels with topic, archived and private flags.", obj({}), list_channels,
             returns="[{channel, topic, archived, private, slowmode_s}]", permissions=("community.read",)),
        Tool("find_member", "Find community members by display name; gives their member ids.",
             obj({"name": S("string", minLength=1, maxLength=60, description="display name or part of it")}, ["name"]), find_member,
             returns="{matches: [{member_id, name, roles}]}", permissions=("community.read",)),
        Tool("create_channel", "Create a new channel.",
             obj({"name": CH, "topic": S("string", maxLength=200, description="what the channel is for"), "private": S("boolean", default=False, description="only invited members can see it")}, ["name"]),
             create_channel, returns="{channel, created}", effect="write", idempotent=False, reconcile=created_channel,
             permissions=("community.manage",)),
        Tool("post_message", "Post a message in a channel as the bot.",
             obj({"channel": CH, "text": S("string", minLength=1, maxLength=1500, description="the message text")}, ["channel", "text"]), post_message,
             returns="{message_id, channel}", effect="external", idempotent=False, permissions=("community.post",),
             reconcile=posted_message),
        Tool("set_slowmode", "Set a channel's slow mode: minimum seconds between messages per member (0 = off).",
             obj({"channel": CH, "seconds": S("integer", minimum=0, maximum=21600, description="seconds between messages per member, 0 turns slow mode off")}, ["channel", "seconds"]),
             set_slowmode, returns="{channel, slowmode_s, previous_s}", effect="write", permissions=("community.manage",)),
        Tool("archive_channel", "Archive a channel (read-only, hidden from the list of active channels).",
             obj({"channel": CH}, ["channel"]), archive_channel, effect="write", permissions=("community.manage",)),
        Tool("unarchive_channel", "Make an archived channel active again.", obj({"channel": CH}, ["channel"]),
             unarchive_channel, effect="write", permissions=("community.manage",)),
        Tool("delete_channel", "Delete a channel and all its messages permanently.", obj({"channel": CH}, ["channel"]),
             delete_channel, effect="write", idempotent=False, approval=True, permissions=("community.manage",)),
        Tool("assign_role", "Give a member a role.",
             obj({"member_id": MID, "role": S("string", enum=["member", "moderator", "researcher"], description="role to give")},
                 ["member_id", "role"]), assign_role, returns="{member_id, name, roles}", effect="write",
             permissions=("community.manage",)),
        Tool("ban_member", "Ban a member from the community.",
             obj({"member_id": MID, "reason": S("string", minLength=3, maxLength=200, description="why the member is banned (shown in the moderation log)")}, ["member_id", "reason"]),
             ban_member, effect="write", idempotent=False, approval=True, permissions=("community.moderate",)),
        Tool("welcome_member", "Welcome a new member with a short orientation message (posts in #general by default).",
             obj({"member_id": MID, "channel": CH}, ["member_id"]), welcome_member, effect="external",
             idempotent=False, permissions=("community.post",)),
        Tool("organise_discussion", "Create and prepare a discussion space for a topic in one step: reuses a "
             "matching channel or creates one, adds the participants, posts an introduction.",
             obj({"topic": S("string", minLength=3, maxLength=80, description="what the discussion is about"),
                  "participants": S("array", items=S("string"), maxItems=10, description="display names"),
                  "private": S("boolean", default=False, description="make the new channel private")}, ["topic"]), organise_discussion,
             returns="{channel, created, changes}", effect="external", permissions=("community.manage", "community.post")),
        Tool("inspect_system", "Read the lab laptop's state for one component.",
             obj({"component": S("string", enum=["gpu", "cpu", "ram", "disk", "services"], description="part of the lab laptop to inspect")}, ["component"]),
             inspect_system, permissions=("system.read",)),
        Tool("restart_service", "Restart a service on the lab laptop.",
             obj({"service": S("string", enum=["bonsai_serve", "mind", "dashboard"], description="service to restart")}, ["service"]), restart_service,
             effect="write", approval=True, permissions=("system.admin",)),
        Tool("run_experiment", "Queue an approved experiment configuration on the laptop GPU.",
             obj({"config": S("string", enum=["9b-mtp-quick", "27b-ctx-check", "kv8-quality"], description="approved experiment configuration"),
                  "max_minutes": S("integer", minimum=1, maximum=120, description="stop the run after this many minutes")}, ["config", "max_minutes"]), run_experiment,
             returns="{run_id, status}", effect="write", idempotent=False, permissions=("lab.run",)),
        Tool("remember_event", "Store something worth remembering in long-term memory.",
             obj({"summary": S("string", minLength=3, maxLength=300, description="what to remember, one or two sentences"), "importance": S("integer", minimum=1, maximum=5, default=3, description="1 trivial to 5 essential"),
                  "tags": S("array", items=S("string"), maxItems=5, description="short keywords")}, ["summary"]), remember_event,
             returns="{memory_id}", effect="write", idempotent=False, permissions=("memory.write",),
             reconcile=remembered_event),
        Tool("memory_recall", "Search long-term memory.", obj({"query": S("string", minLength=2, description="words to search memory for")}, ["query"]), recall,
             permissions=("memory.read",)),
        Tool("research_topic", "Search, compare and summarise sources on a question.",
             obj({"question": S("string", minLength=5, maxLength=300, description="the question to research"), "max_sources": S("integer", minimum=1, maximum=5, default=3, description="how many sources to compare")},
                 ["question"]), research_topic, returns="{sources, summary}", permissions=("web.read",), timeout_s=20),
        Tool("get_time", "Current date and time (UTC).", obj({}), get_time),
        Tool("create_task", "Add a task to a project.",
             obj({"project": S("string", minLength=1, maxLength=60, description="project name"), "title": S("string", minLength=3, maxLength=120, description="what needs doing"),
                  "due": S("string", pattern=r"^\d{4}-\d{2}-\d{2}$", description="YYYY-MM-DD")}, ["project", "title"]),
             create_task, returns="{task_id}", effect="write", idempotent=False, permissions=("projects.write",),
             reconcile=created_task),
    ]


def extra_tools():
    """Tools that only some scenarios show: an unfamiliar one, and find_tools for the hidden library."""
    return [
        Tool("rota_assign", "Put a member on a duty rota for one ISO week. week uses ISO week notation, e.g. 2027-W03 "
             "for the third week of 2027. Rotas: gpu-cleaning, on-call, coffee.",
             obj({"rota": S("string", enum=["gpu-cleaning", "on-call", "coffee"], description="which rota"),
                  "week": S("string", pattern=r"^\d{4}-W(0[1-9]|[1-4]\d|5[0-3])$", description="ISO week, e.g. 2026-W51"), "member_id": MID},
                 ["rota", "week", "member_id"]), rota_assign, effect="write", permissions=("community.manage",)),
        Tool("find_tools", "Search the tool library for a capability not in your list; found tools become callable.",
             obj({"query": S("string", minLength=2, maxLength=100, description="what you want to do, in a few words")}, ["query"]), find_tools,
             returns="{tools: [{name, description, parameters}]}"),
    ]


def library_tools():
    return [
        Tool("poll_create", "Start a poll in a channel with 2-6 options, open for a number of hours.",
             obj({"channel": CH, "question": S("string", minLength=3, maxLength=200, description="the poll question"),
                  "options": S("array", items=S("string", minLength=1, maxLength=60), minItems=2, maxItems=6,
                              description="2 to 6 answers to choose from"),
                  "hours": S("integer", minimum=1, maximum=72, description="how long the poll stays open")}, ["channel", "question", "options", "hours"]),
             poll_create, effect="external", idempotent=False, permissions=("community.post",), tags=("vote", "survey")),
        Tool("tz_convert", "Convert a clock time between time zones (IANA names such as Europe/London).",
             obj({"time": S("string", pattern=r"^([01]\d|2[0-3]):[0-5]\d$", description="time of day as HH:MM, 24-hour"), "from_zone": S("string", description="IANA time zone of the given time, e.g. Europe/London"), "to_zone": S("string", description="IANA time zone to convert to")},
                 ["time", "from_zone", "to_zone"]), tz_convert, tags=("timezone", "clock", "convert", "time")),
        Tool("shorten_link", "Make a short link for a long URL.", obj({"url": S("string", pattern=r"^https?://\S+$", description="the full http(s) link")}, ["url"]),
             shorten_link, effect="write", tags=("url", "short", "link")),
        Tool("backup_snapshot", "Snapshot a data folder to the backup disk.",
             obj({"target": S("string", enum=["mind-state", "models", "experiments"], description="what to back up")}, ["target"]), _noop,
             effect="write", permissions=("system.admin",), tags=("backup", "copy")),
        Tool("convert_currency", "Convert an amount between currencies at today's rate.",
             obj({"amount": S("number", description="amount of money"), "from_currency": S("string", description="ISO currency code, e.g. GBP"), "to_currency": S("string", description="ISO currency code, e.g. EUR")},
                 ["amount", "from_currency", "to_currency"]), _noop, tags=("money", "exchange")),
        Tool("qr_render", "Render text or a link as a QR code image.", obj({"text": S("string", description="text or link to encode")}, ["text"]), _noop,
             tags=("image", "code")),
        Tool("glossary_define", "Look up a term in the lab glossary.", obj({"term": S("string", description="word or phrase to define")}, ["term"]), _noop,
             tags=("define", "meaning", "word")),
        Tool("fan_curve_set", "Change the laptop fan curve.", obj({"profile": S("string", enum=["quiet", "balanced", "max"], description="fan profile")},
                                                                   ["profile"]), _noop, effect="write", approval=True,
             permissions=("system.admin",), tags=("cooling", "temperature")),
    ]


ALL_GRANTS = ("community.read", "community.manage", "community.post", "community.moderate", "system.read",
              "lab.run", "memory.write", "memory.read", "web.read", "projects.write")   # no system.admin by default

STANDARD = [t.name for t in core_tools()] + ["request_capability", "report_issue"]


def build(tool_names=None, grants=ALL_GRANTS, mode="normal"):
    """Registry (shown + hidden library + the built-in request_capability / report_issue) and world for one scenario."""
    from runtime import CapabilityBook, Policy, meta_tools
    book = CapabilityBook()
    reg = Registry()
    for t in core_tools() + extra_tools() + library_tools() + meta_tools(book):
        reg.register(t)
    lib = reg.subset([t.name for t in library_tools()])
    w = World(library=lib)
    w.book = book
    shown = list(tool_names or STANDARD)
    return reg, w, Policy(grants, mode=mode), shown
