"""Writes the canonical fixtures (fixtures/*.json) from the cases below, so hashes and expected answers are
computed, not typed by hand. Run after changing a case, then `python3 stamp_versions.py`.

Each schema case file: {"def": "<file>#/$defs/<name>", "valid": bool, "case": valid|invalid|denied|pending_approval|
cancel|failure, "why": "...", "value": ...}. Scenario files (fixtures/scenarios/) drive reference.py and the Rust
mirror step by step and pin every answer."""
import copy
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from reference import Authority, CancelBook, args_sha256, audit_chain  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "fixtures")
T0 = 1765573200000   # 2026-12-12T21:00:00Z

ACT, TOOL, MEM, CAP, EV = ("activity.schema.json#/$defs/", "tool.schema.json#/$defs/", "memory.schema.json#/$defs/",
                           "capability.schema.json#/$defs/", "eval.schema.json#/$defs/")
cases = {}


def case(group, name, ref, valid, kind, why, value):
    cases.setdefault(group, []).append((name, {"def": ref, "valid": valid, "case": kind, "why": why, "value": value}))


PERSON = {"kind": "person", "id": "reuben"}
MODEL = {"kind": "model", "id": "bonsai-9b"}


def arg(t, d, **kw):
    return dict(type=t, description=d, **kw)


def contract(name, effect, approval, needs=(), origin="core", props=None, req=()):
    return {"name": name, "purpose": f"{name} (fixture)", "output": "JSON", "needs": list(needs), "effect": effect,
            "retry_safe": effect == "read_only", "approval": approval, "origin": origin, "timeout_ms": 10000,
            "args": {"type": "object", "properties": props or {}, "required": list(req), "additionalProperties": False}}


BAN = contract("discord_ban", "changes_others", "always", ["discord_moderate"],
               props={"user": arg("string", "member id", maxLength=32), "reason": arg("string", "why", maxLength=200)},
               req=["user", "reason"])
NOTES = contract("notes_append", "changes_own", "first_use", ["notes"],
                 props={"path": arg("string", "file in the notes folder", format="relative_path"),
                        "text": arg("string", "text to add", maxLength=2000)}, req=["path", "text"])
CLOCK = contract("clock_now", "read_only", "never")
FETCH = contract("web_fetch", "read_only", "never", ["network"],
                 props={"url": arg("string", "page address", format="url"),
                        "max_kb": arg("integer", "size cap", minimum=1, maximum=512)}, req=["url"])
CHESS = contract("chess_move", "read_only", "never", [], origin="community",
                 props={"fen": arg("string", "position", maxLength=100),
                        "style": arg("string", "playing style", enum=["pawns", "traps", "solid"])}, req=["fen"])

# ------------------------------------------------------------------ activity
case("activity", "metadata_full", ACT + "request_metadata", True, "valid", "every field",
     {"request_id": "req_eas_42", "activity_id": "act_0042", "priority": "background", "class": "research", "rank": 4,
      "deadline_ms": None, "pausable": True, "conversation": "discord:general"})
case("activity", "metadata_empty", ACT + "request_metadata", True, "valid", "absent fields = today's behaviour", {})
case("activity", "metadata_cancel_handle", ACT + "request_metadata", False, "invalid",
     "a cancel handle is not request metadata (PR 38 emitted cancel: eas:42)", {"priority": "background", "cancel": "eas:42"})
case("activity", "metadata_bad_request_id", ACT + "request_metadata", False, "invalid",
     "request_id needs the req_ prefix (serve.py generated req-<hex>)", {"request_id": "req-1a2b3c"})
case("activity", "metadata_bad_priority", ACT + "request_metadata", False, "invalid", "two priorities only",
     {"priority": "urgent"})
case("activity", "metadata_fractional_rank", ACT + "request_metadata", False, "invalid",
     "rank is an integer 0-9; escalation arithmetic stays inside the producer", {"rank": 0.5})
case("activity", "metadata_unknown_class", ACT + "request_metadata", False, "invalid", "one shared class list",
     {"class": "direct_interaction"})
case("activity", "body_plain", ACT + "chat_request_body", True, "valid", "a plain OpenAI request",
     {"model": "bonsai", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 16})
case("activity", "body_with_cancel", ACT + "chat_request_body", False, "invalid",
     "cancellation goes through POST /v1/cancel, never a body field",
     {"messages": [{"role": "user", "content": "hi"}], "cancel": "eas:42"})
case("activity", "cancel_request", ACT + "cancel_request", True, "cancel", "POST /v1/cancel body",
     {"request_id": "req_eas_42"})
case("activity", "cancel_request_handle", ACT + "cancel_request", False, "invalid", "a handle is not an identity",
     {"cancel": "eas:42"})
for name, v, ok, why in [
        ("cancel_completed", {"request_id": "req_a001", "result": "completed", "state_before": "waiting"}, True,
         "it was waiting and never ran"),
        ("cancel_accepted", {"request_id": "req_a001", "result": "accepted", "state_before": "running"}, True,
         "stop delivered; ends at the next pass boundary"),
        ("cancel_too_late", {"request_id": "req_a001", "result": "too_late", "state_before": "finished",
                             "final_reason": "stop"}, True, "already finished; nothing changed"),
        ("cancel_unknown", {"request_id": "req_a001", "result": "unknown", "state_before": None}, True,
         "never seen or forgotten"),
        ("cancel_completed_but_running", {"request_id": "req_a001", "result": "completed", "state_before": "running"},
         False, "a running request can't be completed by a cancel: it is accepted"),
        ("cancel_too_late_no_reason", {"request_id": "req_a001", "result": "too_late", "state_before": "finished"},
         False, "too_late says how it ended"),
        ("cancel_bool_shape", {"cancelled": True, "state": "running"}, False,
         "qzjcry serve.py's current answer; needs request_id/result/state_before")]:
    case("activity", name, ACT + "cancel_response", ok, "cancel", why, v)
case("activity", "event_finished", ACT + "lifecycle_event", True, "cancel", "finished carries its reason",
     {"request_id": "req_a001", "event": "finished", "at_ms": T0 + 900, "finish_reason": "cancelled"})
case("activity", "event_finished_no_reason", ACT + "lifecycle_event", False, "invalid", "finished needs a reason",
     {"request_id": "req_a001", "event": "finished", "at_ms": T0 + 900})
case("activity", "event_queued_with_reason", ACT + "lifecycle_event", False, "invalid", "only finished has a reason",
     {"request_id": "req_a001", "event": "queued", "at_ms": T0, "finish_reason": "stop"})
case("activity", "activity_running", ACT + "activity", True, "valid", "a background research activity",
     {"activity_id": "act_0042", "class": "research", "priority": "background", "rank": 4, "pausable": True,
      "state": "running", "producer": {"app": "discord", "device": "laptop"}, "created_at_ms": T0,
      "requests": ["req_eas_42"], "tool_calls": []})
case("activity", "activity_cancelled", ACT + "activity", True, "cancel", "cancelled with a reason",
     {"activity_id": "act_0043", "class": "participate", "priority": "interactive", "state": "cancelled",
      "cancel_reason": "the conversation moved on", "producer": {"app": "discord", "device": "laptop"},
      "created_at_ms": T0})
case("activity", "activity_cancelled_no_reason", ACT + "activity", False, "invalid", "a cancel says why",
     {"activity_id": "act_0043", "class": "participate", "priority": "interactive", "state": "cancelled",
      "producer": {"app": "discord", "device": "laptop"}, "created_at_ms": T0})

# ------------------------------------------------------------------ tool
for c in (BAN, NOTES, CLOCK, FETCH, CHESS):
    case("tool", "contract_" + c["name"], TOOL + "tool_contract", True, "valid", "a portable contract", c)
case("tool", "contract_post_unguarded", TOOL + "tool_contract", False, "invalid",
     "changing what others see with approval never must need a capability a person granted",
     contract("chat_post", "changes_others", "never", []))
case("tool", "contract_post_with_grant", TOOL + "tool_contract", True, "valid",
     "a resident's ordinary post: covered by the community.post permission, no per-message approval",
     contract("chat_post", "changes_others", "never", ["community.post"],
              props={"text": arg("string", "message", maxLength=2000)}, req=["text"]))
case("tool", "contract_experimental_write_never", TOOL + "tool_contract", False, "invalid",
     "an experimental tool that changes anything is approved every time",
     dict(copy.deepcopy(NOTES), origin="experimental", approval="never"))
case("tool", "contract_no_area", TOOL + "tool_contract", False, "invalid", "names are area_verb",
     dict(copy.deepcopy(CLOCK), name="clock"))
case("tool", "contract_rich_schema", TOOL + "tool_contract", False, "invalid",
     "arrays and objects are outside the portable argument subset",
     dict(copy.deepcopy(CLOCK), args={"type": "object", "properties": {"tags": {"type": "array", "description": "x"}},
                                      "required": [], "additionalProperties": False}))
case("tool", "grant_capability", TOOL + "permission_grant", True, "valid", "permission to moderate (a category)",
     {"grant_id": "grant_mod1", "scope": {"capability": "discord_moderate"}, "granted_by": PERSON,
      "granted_at_ms": T0, "audit_id": "aud_0001"})
case("tool", "grant_by_model", TOOL + "permission_grant", False, "denied", "a model can't grant itself anything",
     {"grant_id": "grant_mod2", "scope": {"capability": "discord_moderate"}, "granted_by": MODEL,
      "granted_at_ms": T0, "audit_id": "aud_0002"})
ARGS_A = {"user": "u_1001", "reason": "spam links"}
case("tool", "proposal", TOOL + "call_proposal", True, "valid", "a proposed operation",
     {"call_id": "call_0001", "request_id": "req_a001", "tool": "discord_ban", "args": ARGS_A})
case("tool", "check_pending", TOOL + "check_result", True, "pending_approval", "permission held, operation not approved",
     {"call_id": "call_0001", "status": "pending_approval",
      "approval_request": {"call_id": "call_0001", "tool": "discord_ban", "args": ARGS_A, "args_sha256": args_sha256(ARGS_A),
                           "effect": "changes_others", "kind": "operation", "reason": "ban needs your yes each time"}})
case("tool", "check_allowed_by_approval", TOOL + "check_result", True, "valid", "covered by one approval",
     {"call_id": "call_0001", "status": "allowed", "covered_by": {"approval_id": "apr_0001"}})
case("tool", "check_two_covers", TOOL + "check_result", False, "invalid", "exactly one thing covers a call",
     {"call_id": "call_0001", "status": "allowed", "covered_by": {"approval_id": "apr_0001", "grant_id": "grant_mod1"}})
case("tool", "check_denied", TOOL + "check_result", True, "denied", "no permission for the category",
     {"call_id": "call_0001", "status": "rejected",
      "error": {"error": "not_permitted", "capability": "discord_moderate", "target": None}})
case("tool", "check_invalid_args", TOOL + "check_result", True, "invalid", "every problem at once",
     {"call_id": "call_0002", "status": "rejected",
      "error": {"error": "invalid_args", "problems": [{"path": "args.reason", "issue": "missing", "expected": "text, up to 200 characters"},
                                                      {"path": "args.days", "issue": "unexpected", "expected": "one of: reason, user"}]}})
case("tool", "check_unknown_tool", TOOL + "check_result", True, "invalid", "a near name is offered",
     {"call_id": "call_0003", "status": "rejected", "error": {"error": "unknown_tool", "tool": "discord_bann", "did_you_mean": "discord_ban"}})
case("tool", "approval_yes", TOOL + "approval", True, "pending_approval", "a person's yes to one call and one argument set",
     {"approval_id": "apr_0001", "call_id": "call_0001", "tool": "discord_ban", "args_sha256": args_sha256(ARGS_A),
      "decision": "approved", "decided_by": PERSON, "decided_at_ms": T0 + 5000, "single_use": True})
case("tool", "approval_reusable", TOOL + "approval", False, "invalid", "approvals are single use",
     {"approval_id": "apr_0001", "call_id": "call_0001", "tool": "discord_ban", "args_sha256": args_sha256(ARGS_A),
      "decision": "approved", "decided_by": PERSON, "decided_at_ms": T0 + 5000, "single_use": False})
case("tool", "approval_without_args", TOOL + "approval", False, "invalid", "an approval names the argument hash",
     {"approval_id": "apr_0001", "call_id": "call_0001", "tool": "discord_ban",
      "decision": "approved", "decided_by": PERSON, "decided_at_ms": T0 + 5000, "single_use": True})
case("tool", "approval_by_runtime", TOOL + "approval", False, "denied", "only a person approves",
     {"approval_id": "apr_0002", "call_id": "call_0001", "tool": "discord_ban", "args_sha256": args_sha256(ARGS_A),
      "decision": "approved", "decided_by": {"kind": "runtime", "id": "auto"}, "decided_at_ms": T0, "single_use": True})
case("tool", "exec_done", TOOL + "execution", True, "valid", "ran and changed something",
     {"call_id": "call_0001", "approval_id": "apr_0001", "state": "done",
      "outcome": {"status": "done", "output": {"banned": "u_1001"}, "changed": ["u_1001 banned"]},
      "effect_status": "applied", "started_at_ms": T0 + 6000, "ended_at_ms": T0 + 6400, "audit_id": "aud_0009"})
case("tool", "exec_failed", TOOL + "execution", True, "failure", "a tool failure comes back as data",
     {"call_id": "call_0004", "grant_id": "grant_net1", "state": "failed",
      "outcome": {"status": "failed", "kind": "unavailable", "message": "laptop asleep", "retry_safe": True},
      "effect_status": "none", "audit_id": "aud_0010"})
case("tool", "exec_cancelled_after_submit", TOOL + "execution", True, "cancel",
     "scheduler cancel after the post was submitted: the effect is unknown, not rolled back",
     {"call_id": "call_0005", "approval_id": "apr_0005", "state": "cancelled",
      "outcome": {"status": "failed", "kind": "cancelled", "message": "activity cancelled", "retry_safe": False},
      "effect_status": "unknown", "audit_id": "aud_0011"})
case("tool", "exec_done_with_failure", TOOL + "execution", False, "invalid", "state and outcome agree",
     {"call_id": "call_0004", "state": "done",
      "outcome": {"status": "failed", "kind": "internal", "message": "x", "retry_safe": False},
      "effect_status": "none", "audit_id": "aud_0012"})
case("tool", "exec_running_with_outcome", TOOL + "execution", False, "invalid", "running has no outcome yet",
     {"call_id": "call_0004", "state": "running", "outcome": {"status": "done", "output": 1, "changed": []},
      "effect_status": "unknown", "audit_id": "aud_0013"})
case("tool", "exec_two_covers", TOOL + "execution", False, "invalid", "one cover per execution",
     {"call_id": "call_0001", "approval_id": "apr_0001", "grant_id": "grant_mod1", "state": "running",
      "effect_status": "unknown", "audit_id": "aud_0014"})
case("tool", "skill_request", TOOL + "skill_request", True, "pending_approval", "asking is not getting",
     {"skill_request_id": "skill_0001", "capability_wanted": "play chess on Discord with Stockfish",
      "why": "members asked for a game", "status": "pending", "requested_at_ms": T0})

# ------------------------------------------------------------------ memory
PROV_EXPLICIT = {"sources": [{"type": "turn", "ref": "discord:general:1182", "conversation": "discord:general"}],
                 "created_at_ms": T0, "app": "multimodal", "device": "laptop", "method": "explicit"}
PROV_INFERRED = {"sources": [{"type": "turn", "ref": "chat:7:44"}], "created_at_ms": T0, "app": "steward",
                 "device": "laptop", "method": "inferred", "extractor": "bonsai-9b/steward-v1", "confidence": 0.7}
case("memory", "explicit_fact", MEM + "item", True, "valid", "kept verbatim, said in so many words",
     {"contract": "memory/1.0", "item_id": "mem_0001", "kind": "fact", "text": "My cat is called Pixel.",
      "subject": "cat", "provenance": PROV_EXPLICIT, "version": 1, "status": "active"})
case("memory", "inferred_observation", MEM + "item", True, "valid", "a model's conclusion, with confidence",
     {"item_id": "mem_0002", "kind": "observation", "text": "Seems to prefer short answers in the evening.",
      "provenance": PROV_INFERRED, "version": 1, "status": "active"})
case("memory", "inferred_no_confidence", MEM + "item", False, "invalid",
     "an inferred item must say how sure and who inferred it",
     {"item_id": "mem_0003", "kind": "observation", "text": "Likes chess.",
      "provenance": {k: v for k, v in PROV_INFERRED.items() if k != "confidence"}, "version": 1, "status": "active"})
case("memory", "no_provenance", MEM + "item", False, "invalid", "provenance is mandatory",
     {"item_id": "mem_0004", "kind": "fact", "text": "x", "version": 1, "status": "active"})
case("memory", "no_source", MEM + "item", False, "invalid", "at least one source turn or event",
     {"item_id": "mem_0005", "kind": "fact", "text": "x", "version": 1, "status": "active",
      "provenance": dict(PROV_EXPLICIT, sources=[])})
case("memory", "superseding_version", MEM + "item", True, "valid", "version 2 names what it replaces",
     {"item_id": "mem_0006", "kind": "preference", "text": "Answers in British English.", "provenance": PROV_EXPLICIT,
      "version": 2, "supersedes": "mem_0001", "status": "active"})
case("memory", "version2_orphan", MEM + "item", False, "invalid", "a later version must say what it supersedes",
     {"item_id": "mem_0007", "kind": "fact", "text": "x", "provenance": PROV_EXPLICIT, "version": 2, "status": "active"})
case("memory", "superseded_no_link", MEM + "item", False, "invalid", "superseded items point at their successor",
     {"item_id": "mem_0008", "kind": "fact", "text": "x", "provenance": PROV_EXPLICIT, "version": 1, "status": "superseded"})
case("memory", "issue_item", MEM + "item", True, "failure", "the tool runtime's issue log is typed memory",
     {"item_id": "mem_0009", "kind": "issue", "text": "web_fetch timed out 3 times on example.org",
      "provenance": {"sources": [{"type": "tool_result", "ref": "call_0004"}], "created_at_ms": T0, "app": "tooluse",
                     "device": "laptop", "method": "explicit"}, "version": 1, "status": "active"})

# ------------------------------------------------------------------ capability
PROFILE = {"contract": "capability/1.0", "profile_id": "laptop.bonsai-9b.nocuda", "profile_version": 3,
           "model": {"name": "Ternary-Bonsai-2-9B", "format": "Q2_0"}, "engine": "nocuda",
           "build": {"engine_build": "65ca3d4"}, "where": "laptop_gpu", "generated_at_ms": T0, "ttl_ms": 60000,
           "capabilities": {"text": {"status": "runnable"}, "streaming": {"status": "runnable"},
                            "tool_calling": {"status": "needs_config", "config": {"serve_flag": "--tools-template"},
                                             "reason": "the tool template is not enabled in this server"},
                            "json_schema": {"status": "runnable"},
                            "long_context": {"status": "needs_config", "config": {"BONSAI_KV": "8"},
                                             "detail": {"max_tokens": 246272}},
                            "agents": {"status": "unavailable", "reason": "server started in single mode",
                                       "retry_after_ms": 0},
                            "vision": {"status": "not_supported"}},
           "limits": {"context_tokens": 65536, "vram_mib": 3430, "decode_tok_s": 77.9}, "exactness": "reference"}
case("capability", "profile_laptop", CAP + "profile", True, "valid", "supported, configured and runnable are different facts", PROFILE)
case("capability", "profile_phone_background", CAP + "profile", True, "failure",
     "the phone lost the GPU in the background",
     dict(copy.deepcopy(PROFILE), profile_id="iphone.bonsai-4b.metal", engine="llamacpp_metal", where="phone",
          build={"engine_build": "25b3634"}, model={"name": "Ternary-Bonsai-2-4B"},
          capabilities={"text": {"status": "unavailable", "reason": "iOS revokes Metal in the background; use the laptop",
                                 "retry_after_ms": 0}}))
case("capability", "profile_no_build", CAP + "profile", False, "invalid", "a profile names the build it describes",
     {k: v for k, v in PROFILE.items() if k != "build"})
case("capability", "profile_no_time", CAP + "profile", False, "invalid", "a profile is dated",
     {k: v for k, v in PROFILE.items() if k != "generated_at_ms"})
case("capability", "unavailable_no_reason", CAP + "profile", False, "invalid", "unavailable says why",
     dict(copy.deepcopy(PROFILE), capabilities={"text": {"status": "unavailable"}}))
case("capability", "runnable_with_config", CAP + "profile", False, "invalid",
     "runnable means runnable as configured; a needed config is needs_config",
     dict(copy.deepcopy(PROFILE), capabilities={"text": {"status": "runnable", "config": {"x": 1}}}))

# ------------------------------------------------------------------ eval
REPORT = {"contract": "eval/1.0", "source": "trajectory_logits",
          "baseline": {"engine_build": "65ca3d4", "config": {"agents": 1}},
          "candidate": {"engine_build": "65ca3d4", "config": {"agents": 8}},
          "splits": [{"prompt_id": "en", "class": "exact"},
                     {"prompt_id": "fr", "class": "near_tie", "position": 59, "baseline_token": 1201,
                      "candidate_token": 877, "gap_baseline": 0.067, "gap_candidate": 0.074, "diff": 0.086, "line": 0.1},
                     {"prompt_id": "zh", "class": "genuine", "position": 92, "baseline_token": 100622,
                      "candidate_token": 103751, "gap_baseline": 0.004, "gap_candidate": 0.014, "diff": 0.107, "line": 0.1}],
          "counts": {"exact": 1, "near_tie": 1, "genuine": 1}}
case("eval", "report", EV + "report", True, "valid", "exact / near-tie / genuine from real trajectories", REPORT)
case("eval", "exact_with_position", EV + "split", False, "invalid", "exact means no split",
     {"prompt_id": "en", "class": "exact", "position": 4})
case("eval", "split_without_diff", EV + "split", False, "invalid", "a split records the measured diff and line",
     {"prompt_id": "fr", "class": "near_tie", "position": 59, "baseline_token": 1, "candidate_token": 2})
case("eval", "report_with_gate", EV + "report", False, "invalid",
     "quality gate verdicts are a separate layer, not part of classification",
     dict(copy.deepcopy(REPORT), gate={"tier": 2, "pass": True}))

# ------------------------------------------------------------------ scenarios
scen = {}


def authority_scenario(name, why, tools, steps):
    a, out = Authority(tools), []
    for st in steps:
        st = dict(st)
        now = st.setdefault("now_ms", T0)
        if st["do"] == "grant":
            a.grant(st["grant"])
        elif st["do"] == "revoke":
            a.revoke(st["grant_id"])
        elif st["do"] == "approve":
            a.approve(st["approval"])
        elif st["do"] == "propose":
            st["expect"] = a.check(st["call"], now)
        elif st["do"] == "execute":
            st["expect"] = a.execute(st["call"], now)
        out.append(st)
    scen[name] = {"kind": "authority", "why": why, "tools": tools, "steps": out}


def g_cap(gid, cap, target=None, exp=None):
    g = {"grant_id": gid, "scope": {"capability": cap, **({"target": target} if target else {})}, "granted_by": PERSON,
         "granted_at_ms": T0, "audit_id": "aud_" + gid[6:]}
    if exp:
        g["expires_at_ms"] = exp
    return g


def g_tool(gid, tool):
    return {"grant_id": gid, "scope": {"tool": tool}, "granted_by": PERSON, "granted_at_ms": T0, "audit_id": "aud_" + gid[6:]}


def appr(aid, cid, tool, args, decision="approved"):
    return {"approval_id": aid, "call_id": cid, "tool": tool, "args_sha256": args_sha256(args), "decision": decision,
            "decided_by": PERSON, "decided_at_ms": T0 + 1000, "single_use": True}


ARGS_B = {"user": "u_2002", "reason": "spam links"}
authority_scenario("moderation_ban", "permission to moderate does not approve a ban; one approved ban approves nothing else",
                   [BAN], [
    {"do": "propose", "note": "no permission for the category", "call": {"call_id": "call_0001", "tool": "discord_ban", "args": ARGS_A}},
    {"do": "grant", "grant": g_cap("grant_mod1", "discord_moderate")},
    {"do": "propose", "note": "permission held, operation still needs a person", "call": {"call_id": "call_0001", "tool": "discord_ban", "args": ARGS_A}},
    {"do": "approve", "approval": appr("apr_0001", "call_0001", "discord_ban", ARGS_A)},
    {"do": "propose", "note": "another member: not approved", "call": {"call_id": "call_0002", "tool": "discord_ban", "args": ARGS_B}},
    {"do": "propose", "note": "same arguments, new operation: not approved", "call": {"call_id": "call_0003", "tool": "discord_ban", "args": ARGS_A}},
    {"do": "propose", "note": "approved call id with changed arguments: not approved", "call": {"call_id": "call_0001", "tool": "discord_ban", "args": ARGS_B}},
    {"do": "propose", "note": "exactly what was approved", "call": {"call_id": "call_0001", "tool": "discord_ban", "args": ARGS_A}},
    {"do": "execute", "call": {"call_id": "call_0001", "tool": "discord_ban", "args": ARGS_A}},
    {"do": "execute", "note": "the approval was used up", "call": {"call_id": "call_0001", "tool": "discord_ban", "args": ARGS_A}},
    {"do": "approve", "approval": appr("apr_0002", "call_0002", "discord_ban", ARGS_B, decision="declined")},
    {"do": "propose", "note": "a declined call stays unapproved", "call": {"call_id": "call_0002", "tool": "discord_ban", "args": ARGS_B}},
])
authority_scenario("first_use_permission", "first_use asks once for a standing permission (own things only)", [NOTES], [
    {"do": "propose", "call": {"call_id": "call_0101", "tool": "notes_append", "args": {"path": "ideas.md", "text": "chess"}}},
    {"do": "grant", "grant": g_tool("grant_notes", "notes_append")},
    {"do": "propose", "call": {"call_id": "call_0102", "tool": "notes_append", "args": {"path": "ideas.md", "text": "more"}}},
    {"do": "propose", "note": "path escapes the folder", "call": {"call_id": "call_0103", "tool": "notes_append", "args": {"path": "../x", "text": "y"}}},
])
authority_scenario("read_only_and_errors", "no permission needed for a pure read; errors the model can act on",
                   [CLOCK, CHESS], [
    {"do": "propose", "call": {"call_id": "call_0201", "tool": "clock_now", "args": {}}},
    {"do": "propose", "call": {"call_id": "call_0202", "tool": "clock_nwo", "args": {}}},
    {"do": "propose", "call": {"call_id": "call_0203", "tool": "weather_today", "args": {}}},
    {"do": "propose", "call": {"call_id": "call_0204", "tool": "chess_move", "args": {"style": "wild", "depth": 3}}},
    {"do": "propose", "call": {"call_id": "call_0205", "tool": "chess_move", "args": {"fen": "8/8/8/8/8/8/8/K6k w - - 0 1", "style": "pawns"}}},
])
authority_scenario("network_target_and_expiry", "a grant for one host covers only that host, and only until it expires",
                   [FETCH], [
    {"do": "grant", "grant": g_cap("grant_net1", "network", target="example.org", exp=T0 + 60000)},
    {"do": "propose", "call": {"call_id": "call_0301", "tool": "web_fetch", "args": {"url": "https://example.org/a"}}},
    {"do": "propose", "call": {"call_id": "call_0302", "tool": "web_fetch", "args": {"url": "https://evil.net/a"}}},
    {"do": "propose", "note": "plain http only on the tailnet", "call": {"call_id": "call_0303", "tool": "web_fetch", "args": {"url": "http://example.org/a"}}},
    {"do": "propose", "note": "the laptop over the tailnet is another host", "call": {"call_id": "call_0308", "tool": "web_fetch", "args": {"url": "http://100.70.1.2:8090/v1"}}},
    {"do": "propose", "call": {"call_id": "call_0304", "tool": "web_fetch", "args": {"url": "https://example.org/a", "max_kb": 999}}},
    {"do": "propose", "now_ms": T0 + 60000, "call": {"call_id": "call_0305", "tool": "web_fetch", "args": {"url": "https://example.org/a"}}},
    {"do": "grant", "grant": g_cap("grant_net2", "network")},
    {"do": "propose", "now_ms": T0 + 60000, "note": "the broad grant covers any host", "call": {"call_id": "call_0307", "tool": "web_fetch", "args": {"url": "https://evil.net/a"}}},
    {"do": "revoke", "grant_id": "grant_net2"},
    {"do": "propose", "now_ms": T0 + 60000, "note": "revoked, and grant_net1 has expired", "call": {"call_id": "call_0306", "tool": "web_fetch", "args": {"url": "https://example.org/a"}}},
])


def cancel_scenario(name, why, steps):
    b, out = CancelBook(), []
    for st in steps:
        st = dict(st)
        r = getattr(b, st["do"])(*([st["request_id"]] + ([st["reason"]] if "reason" in st else [])))
        if st["do"] == "cancel":
            st["expect"] = r
        out.append(st)
    scen[name] = {"kind": "cancel", "why": why, "steps": out, "final_events": b.events}


cancel_scenario("cancel_lifecycle", "completed / accepted / too_late / unknown, and exactly one finished event each", [
    {"do": "submit", "request_id": "req_w001"}, {"do": "cancel", "request_id": "req_w001"},
    {"do": "submit", "request_id": "req_r001"}, {"do": "admit", "request_id": "req_r001"},
    {"do": "cancel", "request_id": "req_r001"}, {"do": "cancel", "request_id": "req_r001"},
    {"do": "boundary", "request_id": "req_r001"}, {"do": "cancel", "request_id": "req_r001"},
    {"do": "submit", "request_id": "req_p001"}, {"do": "admit", "request_id": "req_p001"},
    {"do": "pause", "request_id": "req_p001"}, {"do": "cancel", "request_id": "req_p001"},
    {"do": "finish", "request_id": "req_p001", "reason": "stop"},
    {"do": "submit", "request_id": "req_f001"}, {"do": "admit", "request_id": "req_f001"},
    {"do": "finish", "request_id": "req_f001", "reason": "length"}, {"do": "cancel", "request_id": "req_f001"},
    {"do": "cancel", "request_id": "req_zzzz"},
])

chain = audit_chain([
    {"audit_id": "aud_0001", "at_ms": T0, "actor": PERSON, "event": "grant", "grant_id": "grant_mod1"},
    {"audit_id": "aud_0002", "at_ms": T0 + 10, "actor": MODEL, "event": "proposal", "call_id": "call_0001",
     "tool": "discord_ban", "args_sha256": args_sha256(ARGS_A)},
    {"audit_id": "aud_0003", "at_ms": T0 + 5000, "actor": PERSON, "event": "approval", "call_id": "call_0001",
     "approval_id": "apr_0001", "args_sha256": args_sha256(ARGS_A)},
    {"audit_id": "aud_0004", "at_ms": T0 + 6000, "actor": {"kind": "runtime", "id": "tooluse"}, "event": "execute_end",
     "call_id": "call_0001", "approval_id": "apr_0001", "detail": {"effect_status": "applied", "note": "Grüße"}},
])
tampered = copy.deepcopy(chain)
tampered[2]["args_sha256"] = args_sha256(ARGS_B)
dropped = copy.deepcopy(chain[:1] + chain[2:])
scen["audit_chain"] = {"kind": "audit", "why": "an edited or dropped record is detectable",
                       "chains": [{"name": "intact", "records": chain, "first_bad": None},
                                  {"name": "edited", "records": tampered, "first_bad": 2},
                                  {"name": "dropped", "records": dropped, "first_bad": 1}]}
scen["hashing"] = {"kind": "hashing", "why": "both languages must produce the same bytes and digests",
                   "cases": [{"value": v, "canonical": None, "sha256": None} for v in
                             [ARGS_A, {"b": 1, "a": [True, None, "x"], "c": {"z": "é", "y": -3}}, {}, {"text": "line\n\"quoted\""}]]}
for c in scen["hashing"]["cases"]:
    from reference import canonical_json, sha256_hex  # noqa: E402
    c["canonical"] = canonical_json(c["value"])
    c["sha256"] = sha256_hex(c["canonical"])
scen["freshness"] = {"kind": "freshness", "why": "a profile older than its ttl is unknown",
                     "profile": PROFILE, "checks": [{"now_ms": T0 + 59999, "fresh": True}, {"now_ms": T0 + 60000, "fresh": False}]}
scen["eval_rule"] = {"kind": "eval", "why": "class follows diff vs line; counts match",
                     "reports": [{"report": REPORT, "consistent": True},
                                 {"report": dict(copy.deepcopy(REPORT), counts={"exact": 2, "near_tie": 1, "genuine": 0}), "consistent": False},
                                 {"report": dict(copy.deepcopy(REPORT), splits=[dict(REPORT["splits"][2], **{"class": "near_tie"})],
                                                 counts={"exact": 0, "near_tie": 1, "genuine": 0}), "consistent": False}]}


def main():
    if os.path.isdir(OUT):
        shutil.rmtree(OUT)
    n = 0
    for group, items in cases.items():
        os.makedirs(os.path.join(OUT, group))
        for name, c in items:
            with open(os.path.join(OUT, group, name + ".json"), "w", encoding="utf-8") as f:
                json.dump(c, f, indent=1, ensure_ascii=False, sort_keys=True)
                f.write("\n")
            n += 1
    os.makedirs(os.path.join(OUT, "scenarios"))
    for name, s in scen.items():
        with open(os.path.join(OUT, "scenarios", name + ".json"), "w", encoding="utf-8") as f:
            json.dump(s, f, indent=1, ensure_ascii=False, sort_keys=True)
            f.write("\n")
    print(f"{n} schema cases, {len(scen)} scenarios -> {OUT}")


if __name__ == "__main__":
    main()
