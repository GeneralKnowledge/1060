"""Reference semantics of the contracts: the rules a schema can't express. ixOS entity-core mirrors each function
(tests/contracts.rs); the scenario fixtures pin both to the same answers.

  canonical_json / sha256_hex / args_sha256   the hashing everyone must agree on
  audit_chain / audit_verify                 hash-chained audit records
  Authority                                  permission vs operation approval vs execution (tool/1.0)
  CancelBook                                 POST /v1/cancel results and the request lifecycle (activity/1.0)
  eval_consistent                            split class from diff and line, counts (eval/1.0)
  profile_fresh                              capability profiles go stale (capability/1.0)
"""
import hashlib
import json


# ------------------------------------------------------------------ hashing
def canonical_json(v):
    """Sorted keys, no whitespace, UTF-8 (no \\u escapes for non-ASCII). Keys should be ASCII; numbers in hashed
    values should be integers (float formatting differs between languages)."""
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def args_sha256(args):
    return sha256_hex(canonical_json(args))


# ------------------------------------------------------------------ audit
GENESIS = "0" * 64


def audit_chain(records):
    """Fill seq, prev_hash and hash of records (dicts without them), in order."""
    out, prev = [], GENESIS
    for i, r in enumerate(records):
        r = dict(r, seq=i, prev_hash=prev)
        r.pop("hash", None)
        r["hash"] = sha256_hex(canonical_json(r))
        prev = r["hash"]
        out.append(r)
    return out


def audit_verify(records):
    """Index of the first record that breaks the chain, or None if it holds."""
    prev = GENESIS
    for i, r in enumerate(records):
        body = {k: v for k, v in r.items() if k != "hash"}
        if r.get("seq") != i or r.get("prev_hash") != prev or r.get("hash") != sha256_hex(canonical_json(body)):
            return i
        prev = r["hash"]
    return None


# ------------------------------------------------------------------ tool authority
def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _tailnet(host):
    parts = host.split(".")
    return len(parts) == 4 and all(p.isdigit() for p in parts) and int(parts[0]) == 100 and 64 <= int(parts[1]) < 128


def url_host(u):
    """Host of an https:// address, or of an http:// address on the tailnet (100.64.0.0/10); None otherwise
    (also for user@host). Same rule as entity-core tools.rs."""
    if not isinstance(u, str):
        return None
    if u.startswith("https://"):
        secure, rest = True, u[8:]
    elif u.startswith("http://"):
        secure, rest = False, u[7:]
    else:
        return None
    auth = rest
    for sep in "/?#":
        auth = auth.split(sep, 1)[0]
    if "@" in auth:
        return None
    host = auth.rsplit(":", 1)[0] if ":" in auth else auth
    if not host or (not secure and not _tailnet(host)):
        return None
    return host.lower()


def safe_relative_path(p):
    return bool(p) and not p.startswith("/") and "\\" not in p and "\0" not in p and \
        all(part not in ("", "..", ".") for part in p.split("/"))


def arg_problems(schema, args):
    """[(path, issue)] sorted. issue: missing | unexpected | bad."""
    props, req = schema["properties"], schema["required"]
    out = []
    for k in req:
        if k not in args:
            out.append((f"args.{k}", "missing"))
    for k, v in args.items():
        s = props.get(k)
        if s is None:
            out.append((f"args.{k}", "unexpected"))
            continue
        t = s["type"]
        ok = (t == "string" and isinstance(v, str)) or (t == "boolean" and isinstance(v, bool)) or \
             (t == "integer" and isinstance(v, int) and not isinstance(v, bool))
        if ok and t == "string":
            if "maxLength" in s and len(v) > s["maxLength"]:   # code points, as Rust chars().count()
                ok = False
            if "enum" in s and v not in s["enum"]:
                ok = False
            f = s.get("format")
            if f == "relative_path" and not safe_relative_path(v):
                ok = False
            if f == "url" and url_host(v) is None:
                ok = False
        if ok and t == "integer":
            if "minimum" in s and v < s["minimum"]:
                ok = False
            if "maximum" in s and v > s["maximum"]:
                ok = False
        if not ok:
            out.append((f"args.{k}", "bad"))
    return sorted(out)


class Authority:
    """Permission (standing grants) and operation approval (one call, one argument hash, once) kept apart.

    approval never:     the tool's needs must be covered by grants (no needs: no permission needed).
    approval first_use: needs a grant scoped to this tool; without one the answer is pending_approval kind permission
                        (a person's yes becomes a grant).
    approval always:    needs covered by grants (else not_permitted), AND an approved, unconsumed approval for this
                        call_id, tool and args_sha256 (else pending_approval kind operation). Executing consumes it."""

    def __init__(self, tools):
        self.tools = {t["name"]: t for t in tools}
        self.grants = {}
        self.approvals = {}
        self.consumed = set()

    def grant(self, g):
        self.grants[g["grant_id"]] = g

    def revoke(self, grant_id):
        self.grants.pop(grant_id, None)

    def approve(self, a):
        self.approvals[a["approval_id"]] = a

    def _live(self, now):
        return [g for _, g in sorted(self.grants.items()) if g.get("expires_at_ms") is None or g["expires_at_ms"] > now]

    def check(self, call, now):
        name, args = call["tool"], call.get("args", {})
        t = self.tools.get(name)
        if t is None:
            best = sorted((levenshtein(name, n), n) for n in self.tools)
            dym = best[0][1] if best and best[0][0] <= 3 else None
            return {"status": "rejected", "error": "unknown_tool", "did_you_mean": dym}
        probs = arg_problems(t["args"], args)
        if probs:
            return {"status": "rejected", "error": "invalid_args", "problems": [list(p) for p in probs]}
        live = self._live(now)
        tool_grant = next((g for g in live if g["scope"].get("tool") == name), None)
        if t["approval"] == "first_use":
            if tool_grant is None:
                return {"status": "pending_approval", "kind": "permission"}
            return {"status": "allowed", "covered_by": {"grant_id": tool_grant["grant_id"]}}
        host = next((url_host(args[k]) for k, s in t["args"]["properties"].items()
                     if s.get("format") == "url" and k in args), None)
        cover = None
        if tool_grant is not None:
            cover = {"grant_id": tool_grant["grant_id"]}
        else:
            for cap in t["needs"]:
                g = next((g for g in live if g["scope"].get("capability") == cap and
                          (g["scope"].get("target") is None or g["scope"]["target"] == host)), None)
                if g is None:
                    return {"status": "rejected", "error": "not_permitted", "capability": cap, "target": host}
                cover = cover or {"grant_id": g["grant_id"]}
        if t["approval"] == "never":
            return {"status": "allowed", "covered_by": cover or {"no_permission_needed": True}}
        h = args_sha256(args)
        for aid, a in sorted(self.approvals.items()):
            if aid not in self.consumed and a["call_id"] == call["call_id"] and a["tool"] == name and \
                    a["args_sha256"] == h and a["decision"] == "approved" and a["decided_by"]["kind"] == "person":
                return {"status": "allowed", "covered_by": {"approval_id": aid}}
        return {"status": "pending_approval", "kind": "operation"}

    def execute(self, call, now):
        """Re-checks at execution time; consumes the approval it used. 'executed' or the check result."""
        r = self.check(call, now)
        if r["status"] != "allowed":
            return r
        if "approval_id" in r["covered_by"]:
            self.consumed.add(r["covered_by"]["approval_id"])
        return {"status": "executed", "covered_by": r["covered_by"]}


# ------------------------------------------------------------------ cancellation and lifecycle
class CancelBook:
    """States: waiting -> running <-> paused -> finished. A cancel of a running/paused request takes effect at the
    next pass boundary (boundary()); a waiting one ends at once. Exactly one 'finished' event per request."""

    def __init__(self):
        self.state, self.reason, self.stop_pending, self.events = {}, {}, set(), []

    def _ev(self, rid, ev, reason=None):
        e = {"request_id": rid, "event": ev}
        if reason:
            e["finish_reason"] = reason
        self.events.append(e)

    def submit(self, rid):
        self.state[rid] = "waiting"
        self._ev(rid, "queued")

    def admit(self, rid):
        assert self.state[rid] == "waiting"
        self.state[rid] = "running"
        self._ev(rid, "admitted")

    def pause(self, rid):
        assert self.state[rid] == "running"
        self.state[rid] = "paused"
        self._ev(rid, "paused")

    def resume(self, rid):
        assert self.state[rid] == "paused"
        self.state[rid] = "running"
        self._ev(rid, "resumed")

    def finish(self, rid, reason):
        if self.state[rid] == "finished":
            return
        if rid in self.stop_pending:   # the stop got there first
            reason = "cancelled"
        self.state[rid], self.reason[rid] = "finished", reason
        self.stop_pending.discard(rid)
        self._ev(rid, "finished", reason)

    def boundary(self, rid):
        if rid in self.stop_pending:
            self.finish(rid, "cancelled")

    def cancel(self, rid):
        st = self.state.get(rid)
        if st is None:
            return {"request_id": rid, "result": "unknown", "state_before": None}
        if st == "waiting":
            self.finish(rid, "cancelled")
            return {"request_id": rid, "result": "completed", "state_before": "waiting"}
        if st in ("running", "paused"):
            self.stop_pending.add(rid)
            return {"request_id": rid, "result": "accepted", "state_before": st}
        return {"request_id": rid, "result": "too_late", "state_before": "finished", "final_reason": self.reason[rid]}


# ------------------------------------------------------------------ eval and capability
def eval_consistent(report):
    """Problems with an eval/1.0 report that the schema can't see (empty = consistent)."""
    out, n = [], {"exact": 0, "near_tie": 0, "genuine": 0}
    for i, s in enumerate(report["splits"]):
        n[s["class"]] += 1
        if s["class"] != "exact":
            want = "near_tie" if s["diff"] < s["line"] else "genuine"
            if s["class"] != want:
                out.append(f"splits[{i}]: diff {s['diff']} vs line {s['line']} is {want}, not {s['class']}")
            if s["baseline_token"] == s["candidate_token"]:
                out.append(f"splits[{i}]: a split needs two different tokens")
    if n != report["counts"]:
        out.append(f"counts {report['counts']} != tally {n}")
    return out


def profile_fresh(profile, now_ms):
    return now_ms < profile["generated_at_ms"] + profile["ttl_ms"]
