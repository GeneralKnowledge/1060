"""A fake Discord guild for cloud tests: channels, categories, members, the bot's granular permissions, rate limits.

It enforces the same things the real API would refuse (missing permission, unknown channel, rate limit) so the
governance layer and the resident are tested against refusals, not just happy paths. The real adapter
(discord_adapter.py, later) maps the same Actions onto discord.py / the REST API.
"""
from __future__ import annotations

from collections import defaultdict, deque

from .platform import Action, Adapter

# Discord permission bits (developer docs, "Permissions"). The bot gets these and nothing else; never ADMINISTRATOR.
PERM_BITS = {
    "CREATE_INSTANT_INVITE": 1 << 0, "KICK_MEMBERS": 1 << 1, "BAN_MEMBERS": 1 << 2, "ADMINISTRATOR": 1 << 3,
    "MANAGE_CHANNELS": 1 << 4, "MANAGE_GUILD": 1 << 5, "ADD_REACTIONS": 1 << 6, "VIEW_CHANNEL": 1 << 10,
    "SEND_MESSAGES": 1 << 11, "MANAGE_MESSAGES": 1 << 13, "EMBED_LINKS": 1 << 14, "READ_MESSAGE_HISTORY": 1 << 16,
    "MANAGE_ROLES": 1 << 28, "MANAGE_WEBHOOKS": 1 << 29, "MANAGE_THREADS": 1 << 34, "MODERATE_MEMBERS": 1 << 40,
}
BOT_PERMS = ["VIEW_CHANNEL", "SEND_MESSAGES", "READ_MESSAGE_HISTORY", "ADD_REACTIONS", "EMBED_LINKS",
             "CREATE_INSTANT_INVITE", "MANAGE_CHANNELS", "MANAGE_MESSAGES", "MANAGE_THREADS", "MODERATE_MEMBERS",
             "KICK_MEMBERS", "BAN_MEMBERS"]   # kick/ban held by the bot but gated by human approval in governance
NEEDS = {
    "say": ["SEND_MESSAGES"], "welcome": ["SEND_MESSAGES"], "react": ["ADD_REACTIONS"],
    "create_room": ["MANAGE_CHANNELS"], "archive_room": ["MANAGE_CHANNELS"], "unarchive_room": ["MANAGE_CHANNELS"],
    "set_room_topic": ["MANAGE_CHANNELS"], "publish_rules": ["SEND_MESSAGES", "MANAGE_MESSAGES"],
    "delete_message": ["MANAGE_MESSAGES"], "timeout": ["MODERATE_MEMBERS"], "remove_timeout": ["MODERATE_MEMBERS"],
    "kick": ["KICK_MEMBERS"], "ban": ["BAN_MEMBERS"], "unban": ["BAN_MEMBERS"],
    "manage_roles": ["MANAGE_ROLES"], "manage_server": ["MANAGE_GUILD"],
}


def permission_integer(perms=BOT_PERMS):
    v = 0
    for p in perms:
        v |= PERM_BITS[p]
    return v


def invite_url(client_id="<APPLICATION_ID>", perms=BOT_PERMS):
    """The bot install link the owner opens (OAuth2, bot scope). Contains no secret."""
    return (f"https://discord.com/oauth2/authorize?client_id={client_id}&scope=bot+applications.commands"
            f"&permissions={permission_integer(perms)}")


class FakeDiscord(Adapter):
    platform = "fake-discord"

    def __init__(self, perms=BOT_PERMS, rate=(5, 5.0)):
        self.perms = set(perms)
        self.channels = {
            "introductions": {"category": "WELCOME", "archived": False, "topic": "", "dynamic": False},
            "rules": {"category": "WELCOME", "archived": False, "topic": "", "dynamic": False},
            "announcements": {"category": "WELCOME", "archived": False, "topic": "", "dynamic": False},
            "general": {"category": "THE COMMUNITY", "archived": False, "topic": "", "dynamic": False},
            "random": {"category": "THE COMMUNITY", "archived": False, "topic": "", "dynamic": False},
            "questions": {"category": "THE COMMUNITY", "archived": False, "topic": "", "dynamic": False},
            "ask-the-ai": {"category": "AI SPACE", "archived": False, "topic": "", "dynamic": False},
            "ai-log": {"category": "AI SPACE", "archived": False, "topic": "public audit log", "dynamic": False},
        }
        self.members: dict[str, dict] = {}
        self.posted: list[dict] = []          # everything the bot did, as the platform saw it
        self.deleted: set[str] = set()
        self.rate_n, self.rate_s = rate
        self.sent: dict[str, deque] = defaultdict(deque)
        self.now = 0.0
        self._n = 0

    def rooms(self):
        return self.channels

    def _id(self):
        self._n += 1
        return f"ai-{self._n}"

    def perform(self, a: Action) -> dict:
        missing = [p for p in NEEDS.get(a.kind, ["?"]) if p not in self.perms]
        if missing:
            return {"ok": False, "id": None, "error": f"missing permission {','.join(missing)}"}
        if a.room and a.kind not in ("create_room",) and a.room not in self.channels:
            return {"ok": False, "id": None, "error": f"unknown channel {a.room}"}
        if a.kind in ("say", "welcome", "publish_rules"):
            q = self.sent[a.room]
            while q and self.now - q[0] > self.rate_s:
                q.popleft()
            if len(q) >= self.rate_n:
                return {"ok": False, "id": None, "error": "rate limited (429)"}
            if self.channels[a.room]["archived"]:
                return {"ok": False, "id": None, "error": "channel is archived (locked)"}
            q.append(self.now)
        mid = self._id()
        if a.kind == "create_room":
            if a.room in self.channels:
                return {"ok": False, "id": None, "error": "channel exists"}
            self.channels[a.room] = {"category": "DYNAMIC ROOMS", "archived": False, "topic": a.text, "dynamic": True,
                                     "created_t": self.now}
        elif a.kind == "archive_room":
            self.channels[a.room].update(archived=True, category="ARCHIVE")
        elif a.kind == "unarchive_room":
            self.channels[a.room].update(archived=False, category="DYNAMIC ROOMS")
        elif a.kind == "set_room_topic":
            self.channels[a.room]["topic"] = a.text
        elif a.kind == "delete_message":
            self.deleted.add(a.target_eid)
        elif a.kind in ("timeout", "remove_timeout", "kick", "ban", "unban"):
            m = self.members.setdefault(a.target_user, {})
            if a.kind == "timeout":
                m["timeout_until"] = self.now + a.seconds
            elif a.kind == "remove_timeout":
                m["timeout_until"] = 0
            else:
                m["status"] = a.kind
        self.posted.append({"t": self.now, "id": mid, "kind": a.kind, "room": a.room, "text": a.text,
                            "user": a.target_user, "eid": a.target_eid, "reply_to": a.reply_to,
                            "nonce": a.meta.get("nonce"),          # Discord's message nonce: links post <-> request
                            "system": a.meta.get("system") or ("audit" if a.meta.get("audit") else None)})
        return {"ok": True, "id": mid, "error": None}
