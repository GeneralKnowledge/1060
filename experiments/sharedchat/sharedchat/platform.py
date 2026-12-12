"""Platform adapter interface: one event format in, one action format out.

The resident never talks to Discord (or Twitch, or a web chat) directly. An adapter turns platform traffic into
`PEvent`s and carries out `Action`s, refusing what the bot account has no permission for. Governance sits between
the resident and the adapter (governance.py), so every action is checked and logged whatever the platform.
"""
from __future__ import annotations

from dataclasses import dataclass, field

EVENT_KINDS = ("msg", "reaction", "join", "leave", "edit", "delete")

# action kind -> what it does (every kind is listed in the constitution's authority table)
ACTION_KINDS = {
    "say": "post a message in a room",
    "react": "add a reaction",
    "welcome": "greet a new or returning member (a say with a reason)",
    "create_room": "create a text channel in the dynamic category",
    "archive_room": "move a dynamic channel to the archive category and lock it",
    "unarchive_room": "undo archive_room",
    "set_room_topic": "set a channel's topic line",
    "publish_rules": "post/update the ordinary room rules (not the constitution)",
    "delete_message": "delete a message (spam)",
    "timeout": "time a member out (Discord: communication_disabled_until)",
    "remove_timeout": "undo timeout",
    "kick": "remove a member (they can rejoin)",
    "ban": "ban a member",
    "unban": "undo ban",
    "manage_roles": "create/assign roles or change permissions",
    "manage_server": "change server settings, ownership, core permissions",
}


@dataclass
class PEvent:
    platform: str
    room: str
    eid: str
    t: float
    user: str
    kind: str = "msg"
    text: str = ""
    reply_to: str | None = None
    labels: dict = field(default_factory=dict)   # simulation ground truth only


@dataclass
class Action:
    kind: str
    room: str | None = None
    text: str = ""
    target_user: str | None = None
    target_eid: str | None = None
    seconds: int = 0
    reason: str = ""             # shown in the public audit channel
    reply_to: str | None = None
    meta: dict = field(default_factory=dict)


class Adapter:
    """What a platform adapter must provide."""
    platform = "abstract"

    def perform(self, action: Action) -> dict:   # -> {"ok": bool, "id": str|None, "error": str|None}
        raise NotImplementedError

    def rooms(self) -> dict:                     # name -> {"category": str, "archived": bool, "topic": str}
        raise NotImplementedError
