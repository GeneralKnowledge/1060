"""The newsroom workflow as a LangGraph state machine with SQLite checkpoints.

reader -> researcher -> auditor -> skeptic -> writer -> verifier -> desk
desk sends a withheld rewrite back to the writer once; then it stays withheld.
A paused model call (file mailbox) or a crash resumes from the last checkpoint.
"""
import sqlite3
from typing import Any, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from . import agents
from .util import RUNS


class Story(TypedDict, total=False):
    story_id: str
    version: int
    url: str
    section: str
    classification: Any
    source: Any
    doc: Any
    claims: list
    evidence: list
    evidence_docs: list
    findings: list
    overruled: list
    rejected: list
    rewrite: Any
    rewrite_checked: Any
    rewrite_rejected: list
    status: str
    coverage: Any
    uncertain_why: Any
    withheld_reasons: list
    writer_attempts: int
    calls: list
    log: list


def _writer(state):
    out = agents.writer(state)
    out["writer_attempts"] = state.get("writer_attempts", 0) + 1
    return out


def _after_desk(state):
    if state.get("status") == "withheld" and state.get("writer_attempts", 0) < 2 \
            and any("rewrite" in r for r in state.get("withheld_reasons", [])):
        return "writer"
    return END


def build(checkpoint=True):
    g = StateGraph(Story)
    for name, fn in [("reader", agents.reader), ("researcher", agents.researcher),
                     ("auditor", agents.auditor), ("skeptic", agents.skeptic),
                     ("writer", _writer), ("verifier", agents.verifier), ("desk", agents.desk)]:
        g.add_node(name, fn)
    g.add_edge(START, "reader")
    for a, b in [("reader", "researcher"), ("researcher", "auditor"), ("auditor", "skeptic"),
                 ("skeptic", "writer"), ("writer", "verifier"), ("verifier", "desk")]:
        g.add_edge(a, b)
    g.add_conditional_edges("desk", _after_desk, ["writer", END])
    saver = None
    if checkpoint:
        RUNS.mkdir(parents=True, exist_ok=True)
        saver = SqliteSaver(sqlite3.connect(RUNS / "checkpoints.sqlite", check_same_thread=False))
    return g.compile(checkpointer=saver)


def run_story(graph, story_id, bbc_version, rerun=None):
    """Run or resume one analysis. Raises llm.Pending if a model answer is awaited.
    rerun=n starts a fresh analysis of the same version (thread "<id>-v<ver>-rerun<n>"), so a
    finished earlier run is not simply returned again; pausing and resuming it works the same way."""
    cfg = {"configurable": {"thread_id": f"{story_id}-v{bbc_version}" + (f"-rerun{rerun}" if rerun else "")}}
    snap = graph.get_state(cfg)
    if snap.values and not snap.next:
        return snap.values                     # already finished
    inp = None if snap.values else {"story_id": story_id, "log": [], "calls": []}
    graph.invoke(inp, cfg)
    return graph.get_state(cfg).values
