"""One robots.txt policy for every fetch BBW makes (BBC articles and evidence alike).

User decision 2026-12-19: a fetch the user asked for (benchmark collection, a pilot run)
must be allowed for BBW-research and Claude-User; unattended fetching (the scout, the
monitor, the loop) must also be allowed for ClaudeBot, because it runs like a crawler.
"""
import os

OWN_AGENT = "BBW-research"
AUTONOMOUS = ["Claude-User", "ClaudeBot"]
USER_REQUESTED = ["Claude-User"]
# BBW_FETCH_MODE=user_requested carries the user's request across processes (run_bbw.sh sets it
# for scout AND analyse, so BBC and evidence fetches in one requested run follow one rule).
_mode = "user_requested" if os.environ.get("BBW_FETCH_MODE") == "user_requested" else "autonomous"


def user_requested():
    """Call once at the start of a run the user explicitly asked for."""
    global _mode
    _mode = "user_requested"
    os.environ["BBW_FETCH_MODE"] = "user_requested"   # child processes inherit it


def mode():
    return _mode


def agents():
    """Every user agent whose robots.txt rules this fetch must satisfy. BBW_ALSO_RESPECT may add agents, never remove them."""
    extra = [a for a in os.environ.get("BBW_ALSO_RESPECT", "").split(",") if a]
    base = USER_REQUESTED if _mode == "user_requested" else AUTONOMOUS
    return [OWN_AGENT] + base + [a for a in extra if a not in base]
