"""Engineering source: new commits in a local git checkout (subject, short sha, files and line counts only).

Nothing else from the repository reaches the screen: no diffs, no file contents, no author emails, no remote URLs.
Subjects pass through the same redaction as every event (tokens, keys, emails, addresses, home paths).
"""
from __future__ import annotations

import subprocess
import time

import events as E
from sources import Source


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], capture_output=True, text=True, timeout=20, check=True).stdout


def log(repo, n=12, rev="--all"):
    out = git(repo, "log", rev, f"-n{n}", "--date-order", "--format=\x1e%H\x1f%ct\x1f%s", "--shortstat")
    rows = []
    for chunk in out.split("\x1e")[1:]:
        head, _, rest = chunk.partition("\n")
        sha, ct, subj = head.split("\x1f", 2)
        files = ins = dels = 0
        for part in rest.strip().split(","):
            part = part.strip()
            if "file" in part:
                files = int(part.split()[0])
            elif "insertion" in part:
                ins = int(part.split()[0])
            elif "deletion" in part:
                dels = int(part.split()[0])
        rows.append({"sha": sha, "at": int(ct), "subject": E.clip(E.redact(subj), 96), "files": files,
                     "ins": ins, "dels": dels})
    return rows


class GitSource(Source):
    name = "git"
    interval = 15.0

    def __init__(self, hub, repo, label=None, announce_existing=0):
        super().__init__(hub)
        self.repo, self.label = repo, label or "repository"
        rows = log(repo)
        self.seen = {r["sha"] for r in rows[announce_existing:]}
        self.hub.try_publish(E.make("git", "status", f"{self.label}: {len(rows)} recent commits", f"git:{rows[0]['sha']}"
                                    if rows else "git:empty", "info",
                                    {"panel": {"kind": "engineering", "repo": self.label, "commits": rows[:8]}}))

    def poll(self):
        rows = log(self.repo)
        new = [r for r in reversed(rows) if r["sha"] not in self.seen]
        for r in new:
            self.seen.add(r["sha"])
            stats = f"{r['files']} files, +{r['ins']} −{r['dels']}"
            panel = {"kind": "engineering", "repo": self.label, "commits": rows[:8]}
            self.hub.try_publish(E.make(
                "git", "commit", f"Commit {r['sha'][:7]}: {r['subject']} ({stats})", f"git:{r['sha']}", "milestone",
                {"panel": panel, "headline": {"kicker": "ENGINEERING", "title": r["subject"],
                                              "subtitle": f"{self.label} · commit {r['sha'][:7]} · {stats}"}},
                at=r["at"]))

    def present_archive(self):
        """Director: put the latest commits on air as an archive segment (dated, not live)."""
        rows = log(self.repo)
        if not rows:
            return False
        newest = time.strftime("%Y-%m-%d %H:%M", time.localtime(rows[0]["at"]))
        tot = sum(r["ins"] + r["dels"] for r in rows[:8])
        self.hub.try_publish(E.make(
            "git", "commit", f"From the archive: the last {min(8, len(rows))} commits in {self.label}, newest {newest}",
            f"git:{rows[0]['sha']}", "info",
            {"panel": {"kind": "engineering", "repo": self.label, "commits": rows[:8]},
             "headline": {"kicker": f"ENGINEERING · FROM THE ARCHIVE · NEWEST {newest}",
                          "title": rows[0]["subject"],
                          "subtitle": f"{self.label} · last {min(8, len(rows))} commits · {tot:,} lines changed"}},
            archive=True))
        return True
