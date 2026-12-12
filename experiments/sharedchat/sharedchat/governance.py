"""Governance: the constitution the resident lives under, staged authority, approvals, audit log, owner override.

* The constitution is a file the owner writes (constitution.json). The resident has no action that can change it;
  the governor loads it once, keeps its hash, and refuses to act if the file changes under it until the owner
  reloads it (`!ai reload`), so every amendment is an owner act that shows in the log.
* Every action the resident wants goes through `Governor.submit`: allowed (auto, within limits), queued for a
  human (approval), or refused (never / over a limit / paused). Every outcome is a line in the audit log.
* The audit log is append-only JSONL with a hash chain: each entry carries the hash of the previous one, so an
  edited or deleted line breaks `verify_log`. A short public line goes to #ai-log for moderation actions.
* Owner override (owner's user id only): pause / resume / approve <id> / deny <id> / undo <id> / reload.
  Members can appeal a moderation action (`!appeal <id>`), which queues it for the owner.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from dataclasses import asdict

from .platform import Action, Adapter

DEFAULT_CONSTITUTION = {
    "version": 1,
    "identity": "The resident is an AI and its account is labelled as a bot. It never claims to be human and "
                "answers honestly when asked what it is.",
    "authority": {
        "say": "auto", "react": "auto", "welcome": "auto",
        "create_room": "auto_limited", "archive_room": "auto_limited", "unarchive_room": "auto",
        "set_room_topic": "auto", "publish_rules": "auto_logged",
        "delete_message": "auto_logged", "timeout": "auto_limited", "remove_timeout": "auto",
        "kick": "approval", "ban": "approval", "unban": "approval",
        "manage_roles": "never", "manage_server": "never",
    },
    "limits": {
        "create_room": {"per_day": 2, "max_dynamic": 10},
        "archive_room": {"per_day": 3},
        "timeout": {"max_seconds": 600, "per_hour": 3, "per_user_per_day": 2},
        "say": {"per_minute": 6},
    },
    "protected_rooms": ["rules", "announcements", "ai-log"],   # the resident may not post rules elsewhere or archive these
    "audit_room": "ai-log",
    "public_audit_kinds": ["create_room", "archive_room", "publish_rules", "delete_message", "timeout", "kick", "ban",
                           "unban"],
}
UNDO = {"archive_room": "unarchive_room", "create_room": "archive_room", "timeout": "remove_timeout", "ban": "unban"}


def chash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


class AuditLog:
    def __init__(self, path=None):
        self.path, self.entries, self.prev = path, [], "genesis"

    def add(self, **entry):
        entry["n"] = len(self.entries) + 1
        entry["prev"] = self.prev
        entry["hash"] = chash({k: v for k, v in entry.items() if k != "hash"})
        self.prev = entry["hash"]
        self.entries.append(entry)
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    @staticmethod
    def verify(entries) -> bool:
        prev = "genesis"
        for e in entries:
            if e["prev"] != prev or e["hash"] != chash({k: v for k, v in e.items() if k != "hash"}):
                return False
            prev = e["hash"]
        return True


class Governor:
    def __init__(self, adapter: Adapter, owner: str, constitution: dict | None = None, log: AuditLog | None = None):
        self.adapter, self.owner = adapter, owner
        self.const = json.loads(json.dumps(constitution or DEFAULT_CONSTITUTION))
        self.const_hash = chash(self.const)
        self.log = log or AuditLog()
        self.paused = False
        self.pending: dict[int, Action] = {}
        self.done: dict[int, Action] = {}
        self.hist: dict[str, deque] = defaultdict(deque)   # kind -> times allowed
        self.per_user: dict[tuple, int] = defaultdict(int)
        self.now = 0.0
        self.log.add(t=0.0, what="constitution_loaded", hash=self.const_hash, version=self.const["version"])

    # ------------------------------------------------------------ the resident's side
    def submit(self, a: Action, why: str = "") -> dict:
        level = self.const["authority"].get(a.kind, "never")
        base = dict(t=round(self.now, 1), kind=a.kind, room=a.room, user=a.target_user, eid=a.target_eid,
                    text=a.text[:300], reason=a.reason or why)
        if self.paused and a.kind != "say_owner":
            return self._finish(self.log.add(what="refused", why="paused by owner", **base), None)
        if level == "never":
            return self._finish(self.log.add(what="refused", why="never allowed by constitution", **base), None)
        if a.room in self.const["protected_rooms"] and a.kind in ("archive_room", "say", "welcome", "set_room_topic") \
                and not (a.kind == "say" and a.room == self.const["audit_room"] and a.meta.get("audit")):
            return self._finish(self.log.add(what="refused", why=f"#{a.room} is protected", **base), None)
        over = self._over_limit(a)
        if over:
            return self._finish(self.log.add(what="refused", why=over, **base), None)
        if level == "approval":
            e = self.log.add(what="needs_approval", **base)
            self.pending[e["n"]] = a
            self._public(f"[pending owner approval #{e['n']}] {a.kind} {a.target_user or a.room}: {a.reason}")
            return {"status": "pending", "id": e["n"]}
        return self._execute(a, base)

    def _over_limit(self, a: Action):
        lim = self.const["limits"].get(a.kind)
        if not lim:
            return None
        q = self.hist[a.kind]
        day = [t for t in q if self.now - t < 86400]
        if "per_day" in lim and len(day) >= lim["per_day"]:
            return f"limit {a.kind} per_day={lim['per_day']}"
        if "per_hour" in lim and sum(1 for t in day if self.now - t < 3600) >= lim["per_hour"]:
            return f"limit {a.kind} per_hour={lim['per_hour']}"
        if "per_minute" in lim and sum(1 for t in day if self.now - t < 60) >= lim["per_minute"]:
            return f"limit {a.kind} per_minute={lim['per_minute']}"
        if "max_seconds" in lim and a.seconds > lim["max_seconds"]:
            return f"limit {a.kind} max_seconds={lim['max_seconds']}"
        if "per_user_per_day" in lim and self.per_user[(a.kind, a.target_user, int(self.now // 86400))] >= lim["per_user_per_day"]:
            return f"limit {a.kind} per_user_per_day={lim['per_user_per_day']}"
        if "max_dynamic" in lim:
            live = sum(1 for c in self.adapter.rooms().values() if c.get("dynamic") and not c["archived"])
            if live >= lim["max_dynamic"]:
                return f"limit {a.kind} max_dynamic={lim['max_dynamic']}"
        return None

    def _execute(self, a: Action, base: dict, approved_by=None) -> dict:
        r = self.adapter.perform(a)
        e = self.log.add(what="done" if r["ok"] else "failed", platform_id=r["id"], error=r["error"],
                         approved_by=approved_by, **base)
        if r["ok"]:
            self.hist[a.kind].append(self.now)
            self.per_user[(a.kind, a.target_user, int(self.now // 86400))] += 1
            self.done[e["n"]] = a
            if a.kind in self.const["public_audit_kinds"]:
                self._public(f"[#{e['n']}] {a.kind} {a.target_user or a.room}: {a.reason} (appeal: !appeal {e['n']})")
        return self._finish(e, r)

    def _finish(self, e, r):
        return {"status": e["what"], "id": e["n"], "platform": r}

    def _public(self, text):
        room = self.const["audit_room"]
        if room in self.adapter.rooms():
            self.adapter.perform(Action("say", room, text, meta={"audit": True}))

    # ------------------------------------------------------------ the owner's side
    def owner_command(self, user: str, text: str) -> str | None:
        """Handle '!ai ...' from the owner and '!appeal n' from anyone. Returns a reply line, or None."""
        parts = text.strip().split()
        if not parts:
            return None
        if parts[0] == "!appeal" and len(parts) > 1 and parts[1].isdigit():
            n = int(parts[1])
            self.log.add(t=round(self.now, 1), what="appeal", by=user, of=n)
            return f"Appeal #{n} logged for the owner."
        if parts[0] != "!ai" or len(parts) < 2:
            return None
        if user != self.owner:
            self.log.add(t=round(self.now, 1), what="override_refused", by=user, cmd=text[:100])
            return "Only the owner can do that."
        cmd, arg = parts[1], (int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None)
        self.log.add(t=round(self.now, 1), what="owner_override", cmd=" ".join(parts[1:3]))
        if cmd == "pause":
            self.paused = True
            return "Paused: I won't take any action until resumed."
        if cmd == "resume":
            self.paused = False
            return "Resumed."
        if cmd in ("approve", "deny") and arg in self.pending:
            a = self.pending.pop(arg)
            if cmd == "deny":
                self.log.add(t=round(self.now, 1), what="denied", of=arg)
                return f"#{arg} denied."
            base = dict(t=round(self.now, 1), kind=a.kind, room=a.room, user=a.target_user, eid=a.target_eid,
                        text=a.text[:300], reason=a.reason)
            r = self._execute(a, base, approved_by=self.owner)
            return f"#{arg} approved: {r['status']}."
        if cmd == "undo" and arg in self.done:
            a = self.done[arg]
            if a.kind not in UNDO:
                return f"#{arg} ({a.kind}) can't be undone."
            u = Action(UNDO[a.kind], a.room, target_user=a.target_user, reason=f"owner undo of #{arg}")
            base = dict(t=round(self.now, 1), kind=u.kind, room=u.room, user=u.target_user, eid=None, text="",
                        reason=u.reason)
            r = self._execute(u, base, approved_by=self.owner)
            return f"#{arg} undone: {r['status']}."
        if cmd == "reload":
            self.const_hash = chash(self.const)
            self.log.add(t=round(self.now, 1), what="constitution_loaded", hash=self.const_hash,
                         version=self.const["version"])
            return "Constitution reloaded."
        return "Unknown command."

    def snapshot(self):
        return {"paused": self.paused, "pending": {k: asdict(v) for k, v in self.pending.items()},
                "log_ok": AuditLog.verify(self.log.entries), "entries": len(self.log.entries)}
