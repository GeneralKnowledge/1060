"""steward.py - Memory Steward, Phase 1 (standalone prototype; no engine changes, stdlib only).

Roles (user's "Autonomous Memory Paging", 2026-12-12):
  observer   Policy.state(): watches prompt size against the usable context (60/75/85/90 %)
  steward    Steward.step(): digests older messages (never the fresh tail) into typed items + segment summaries,
             validates them against the originals, publishes a new memory *version* or nothing
  retriever  ContextBuilder recall: searches the lossless archive (items + original messages) for the newest
             user turn and pins the excerpts to that turn

Safety rules this file keeps:
  * The steward works on the archive (a copy of the history). It never edits a prompt in use; a Session switches
    to a new base (memory version + verbatim tail) only at a turn boundary, between two requests.
  * Every retained claim carries source refs [mN]; numbers must appear in the cited originals; results keep their
    conditions (a kernel-level gain is never stored without saying it is kernel-level).
  * Constraints and decisions are never compressed: the verifier re-detects them in the raw segment and adds any
    the extractor missed, verbatim.
  * Rebuilding: a new base changes the tokens after the system prompt, so the engine rebuilds the recurrent
    (DeltaNet) state by prefilling memory + tail from its system-prompt snapshot. That is a new state, not the old
    one compressed: the memory is a lossy text view; the archive is the lossless part.
"""
import json
import re

from memstore import TYPES, approx_tokens, render_item_text

NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?:\.\d+)?(?:x|%|k|K|M|G|B)?(?![\w])")
REF = re.compile(r"\b(?:PR\s?#?\d+|#\d{2,}|[0-9a-f]{7,40}\b|[\w./-]+\.(?:py|md|sh|h|c|cu|cuh|json|txt)\b|claude/project-thread-\w+)")
SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n+")
CONSTRAINT = re.compile(r"\b(never|always|must( not)?|do not|don't|only (?:when|if|after)|without (?:asking|approval)|"
                        r"stay(?:s)? (?:identical|opt-in)|is not allowed|no (?:downloads|lossy))\b", re.I)
DECISION = re.compile(r"\b(decided|decision|we(?:'ll| will) (?:keep|use|go with|switch)|keep .{1,40} (?:as )?default|"
                      r"chose|approved|go with|make .{1,30} (?:the )?default|instead of|no longer|switch(?:ed)? to)\b", re.I)
QUESTION = re.compile(r"\?\s*$")
NOISE = re.compile(r"^(ok|okay|thanks|thank you|sure|yes|no|great|done)[.! ]*$", re.I)


def numbers(text):
    return {n.rstrip("xX%kKMGB").replace(",", "") for n in NUM.findall(text) if any(c.isdigit() for c in n)}


def words(text):
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2}


def overlap(a, b):
    wa, wb = words(a), words(b)
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


def sentences(text):
    return [s.strip() for s in SENT.split(text) if s and s.strip()]


# ------------------------------------------------------------------ extractors
class RuleExtractor:
    """No-model extractor: sentence rules for constraints, decisions, numbers, questions, references. Cheap (CPU,
    no GPU slot), deterministic, and the verifier's safety net for the LLM extractor. Its summaries are extractive
    (first sentences), which is what a summary-only baseline gets in the cloud test."""
    name = "rules"

    def extract(self, segment, known):
        items = []
        for m in segment:
            for s in sentences(m["content"]):
                if NOISE.match(s) or len(s) < 12:
                    continue
                t = classify(s, m["role"])
                if t is None and m["role"] == "assistant":   # an answer to an open question resolves it
                    qs = [k for k in known if k["type"] == "open_question" and k.get("id", -1) >= 0 and overlap(k["text"], s) >= 0.5]
                    if qs:
                        items.append({"type": "fact", "text": s, "refs": [m["seq"]], "subject": subject(s), "replaces": [qs[-1]["id"]]})
                    continue
                if t is None:
                    continue
                it = {"type": t, "text": s, "refs": [m["seq"]], "subject": subject(s)}
                if t == "result":
                    it["conditions"] = s   # the whole sentence: qualifiers ("kernel-level", "at 30K") survive
                if t == "decision":
                    old = [k for k in known if k["type"] == "decision" and overlap(k["text"], s) >= 0.5]
                    if old and re.search(r"instead of|no longer|switch|revert|replace", s, re.I):
                        it["replaces"] = [old[-1]["id"]]
                items.append(it)
        first = next((m for m in segment if m["role"] == "user"), segment[0])
        summary = f"m{segment[0]['seq']}-m{segment[-1]['seq']}: " + short(" ".join(sentences(first["content"])[:2]), 40)
        return {"items": items, "summary": summary}

    def fold(self, texts):
        return " | ".join(short(t.split(": ", 1)[-1], 14) for t in texts)


def classify(s, role):
    if CONSTRAINT.search(s) and role in ("user", "system"):
        return "constraint"
    if DECISION.search(s):
        return "decision"
    if numbers(s) and re.search(r"tok/s|ms|\bs\b|GB|MB|GiB|MiB|%|x\b|\d+/\d+|tokens|passes|faster|slower", s):
        return "result"
    if QUESTION.search(s) and role == "user":
        return "open_question"
    if REF.search(s):
        return "reference"
    return None


def template(s):
    """A sentence with its numbers removed: two results with the same template measure the same thing."""
    return " ".join(sorted(words(NUM.sub(" ", s))))


def subject(s):
    w = [x for x in re.findall(r"[A-Za-z][\w-]+", s) if x.lower() not in ("the", "and", "for", "with", "this", "that")]
    return " ".join(w[:3]).lower()


def short(s, n):
    w = s.split()
    return " ".join(w[:n]) + (" ..." if len(w) > n else "")


ITEM_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {"type": "array", "maxItems": 24, "items": {
            "type": "object",
            "properties": {
                "type": {"type": "string", "enum": [t for t in TYPES if t != "episodic"]},
                "text": {"type": "string", "maxLength": 300},
                "conditions": {"type": "string", "maxLength": 300},
                "refs": {"type": "array", "items": {"type": "integer"}, "maxItems": 6},
                "replaces": {"type": "array", "items": {"type": "integer"}, "maxItems": 4},
            },
            "required": ["type", "text", "refs"]}},
        "summary": {"type": "string", "maxLength": 600},
    },
    "required": ["items", "summary"],
}

EXTRACT_PROMPT = """You maintain the memory of a long technical conversation. Below are older messages, each tagged [mN].
Extract what will be useful later, as JSON. Types:
- constraint: an instruction or rule that must keep holding (copy it exactly)
- decision: something decided (what, and by whom if stated)
- result: a measured number; put the measurement conditions in "conditions" (hardware, model, context length,
  kernel-level vs end-to-end, exact vs approximate). Never report a number without its conditions.
- open_question, reference (PRs, commits, branches, files), fact, progress, preference
Every item needs "refs": the [mN] numbers it came from. Use only numbers that appear in those messages.
If an item replaces or resolves an existing memory item, list that item's id in "replaces".
"summary": 2-4 sentences on what this part of the conversation was about.

Existing memory items (id: text):
{known}

Messages:
{messages}"""


class LLMExtractor:
    """Extraction by a model behind an OpenAI-style server (our serve.py or llama-server), JSON-schema constrained.
    Requests carry "priority": "background" (ignored by today's serve.py; the scheduler thread owns that field)."""
    name = "llm"

    def __init__(self, url, max_tokens=900, timeout=600):
        self.url, self.max_tokens, self.timeout = url.rstrip("/"), max_tokens, timeout

    def _chat(self, prompt, schema=None, max_tokens=None):
        import urllib.request
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": max_tokens or self.max_tokens,
                "chat_template_kwargs": {"enable_thinking": False}, "priority": "background"}
        if schema:
            body["response_format"] = {"type": "json_schema", "json_schema": {"schema": schema}}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())["choices"][0]["message"]["content"]

    def extract(self, segment, known):
        msgs = "\n".join(f"[m{m['seq']}] {m['role']}: {m['content']}" for m in segment)
        kn = "\n".join(f"{k['id']}: {short(k['text'], 25)}" for k in known[-40:]) or "(none)"
        out = json.loads(self._chat(EXTRACT_PROMPT.format(known=kn, messages=msgs), ITEM_SCHEMA))
        for it in out["items"]:
            it.setdefault("conditions", "")
            it["subject"] = subject(it["text"])
        return out

    def fold(self, texts):
        return self._chat("Merge these consecutive summaries of one conversation into one summary of at most "
                          "5 sentences. Keep every number, PR and decision they mention.\n\n" + "\n".join(texts), max_tokens=400)


# ------------------------------------------------------------------ validation (the "nothing important was lost" check)
def validate(cands, segment, known):
    """Returns (accepted items, report). Rejects items without valid refs or with numbers not in their sources;
    re-detects constraints / decisions / numbered results in the raw segment and adds verbatim any the extractor
    did not cover (the Compaction-Cliff guarantee for the no-loss types)."""
    by_seq = {m["seq"]: m for m in segment}
    known_ids = {k["id"] for k in known}
    ok, rep = [], {"rejected_refs": 0, "rejected_numbers": 0, "added_constraint": 0, "added_decision": 0,
                   "added_result": 0, "added_conditions": 0, "bad_replaces": 0}
    for it in cands:
        if it.get("type") not in TYPES:
            continue
        refs = [r for r in it.get("refs", []) if r in by_seq]
        if not refs:
            rep["rejected_refs"] += 1
            continue
        src = " ".join(by_seq[r]["content"] for r in refs)
        if not numbers(it["text"] + " " + it.get("conditions", "")) <= numbers(src):
            rep["rejected_numbers"] += 1
            continue
        if it["type"] == "result" and not it.get("conditions", "").strip():
            it["conditions"] = next((s for r in refs for s in sentences(by_seq[r]["content"]) if numbers(s) & numbers(it["text"])), src)[:400]
            rep["added_conditions"] += 1
        bad = [x for x in it.get("replaces", []) if x not in known_ids]
        rep["bad_replaces"] += len(bad)
        it["replaces"] = [x for x in it.get("replaces", []) if x in known_ids]
        it["refs"] = refs
        ok.append(it)
    # safety net: rule-detected must-keep sentences
    for m in segment:
        for s in sentences(m["content"]):
            t = classify(s, m["role"])
            if t not in ("constraint", "decision", "result"):
                continue
            same = [it for it in ok if m["seq"] in it["refs"] and (overlap(it["text"] + " " + it.get("conditions", ""), s) >= 0.6
                    or (t == "result" and numbers(s) <= numbers(it["text"] + " " + it.get("conditions", ""))))]
            if same:
                continue
            it = {"type": t, "text": s, "refs": [m["seq"]], "subject": subject(s), "flags": "verbatim-safety-net"}
            if t == "result":
                it["conditions"] = s
            ok.append(it)
            rep["added_" + t] += 1
    return ok, rep


# ------------------------------------------------------------------ the steward
class Steward:
    def __init__(self, store, extractor=None, segment_tokens=1200, fold_after=6, fold_n=4):
        self.store = store
        self.ex = extractor or RuleExtractor()
        self.segment_tokens, self.fold_after, self.fold_n = segment_tokens, fold_after, fold_n
        self.reports = []

    def pending(self, conv, cutoff):
        _, wm = self.store.version(conv)
        return self.store.messages(conv, wm + 1, cutoff)

    def step(self, conv, cutoff, max_segments=None):
        """Digest messages (watermark, cutoff] into a new version. cutoff = the last seq that may be digested (the
        caller keeps the fresh tail out). Returns the new version, or None (nothing to do / failed: the previous
        version stays, the failure is recorded)."""
        msgs = self.pending(conv, cutoff)
        if not msgs:
            return None
        segs, cur, n = [], [], 0
        for m in msgs:
            cur.append(m)
            n += m["tokens"]
            if n >= self.segment_tokens:
                segs.append(cur)
                cur, n = [], 0
        if cur:
            segs.append(cur)
        if max_segments:
            segs = segs[:max_segments]
        try:
            known = self.store.items(conv)
            new_items, new_segs, supersede, rep_all = [], [], [], []
            for seg in segs:
                out = self.ex.extract(seg, known + [dict(it, id=-1 - i) for i, it in enumerate(new_items)])
                items, rep = validate(out["items"], seg, known)
                for it in items:
                    tp = template(it["text"])
                    if TYPES[it["type"]]["policy"] in ("exact", "merge"):
                        pend = [j for j, k in enumerate(new_items) if k["type"] == it["type"] and template(k["text"]) == tp]
                        if pend:   # same measurement again within this step: the newer value replaces the pending one
                            new_items[pend[-1]] = dict(it, refs=sorted(set(it["refs"]) | set(new_items[pend[-1]]["refs"])))
                            continue
                        for k in known:   # same measurement as a published item: newer wins, old -> archive (superseded)
                            if k["type"] == it["type"] and template(k["text"]) == tp and (k["id"], None) not in supersede:
                                supersede.append((k["id"], len(new_items)))
                    elif any(k["type"] == it["type"] and template(k["text"]) == tp for k in known + new_items):
                        continue   # keep-policy repeat (a constraint restated): already held
                    for old in it.get("replaces", []):
                        supersede.append((old, len(new_items)))
                    # merge-policy types: a newer item on the same subject supersedes the older one
                    if TYPES[it["type"]]["policy"] == "merge" and it.get("subject"):
                        for k in known:
                            if k["type"] == it["type"] and k["subject"] == it["subject"]:
                                supersede.append((k["id"], len(new_items)))
                    new_items.append(it)
                new_segs.append({"level": 0, "first": seg[0]["seq"], "last": seg[-1]["seq"], "text": out["summary"]})
                rep_all.append(rep)
            wm = segs[-1][-1]["seq"]
            v, _ = self.store.publish(conv, wm, new_items, new_segs, supersede, note=json.dumps(rep_all)[:500])
            self._fold(conv, v)
            self.reports.append({"version": v, "watermark": wm, "items": len(new_items), "checks": rep_all})
            return v
        except Exception as e:   # noqa: BLE001  recovery: keep the last good version, record why
            self.store.record_failure(conv, f"{type(e).__name__}: {e}")
            self.reports.append({"failed": f"{type(e).__name__}: {e}"})
            return None

    def _fold(self, conv, v):
        """Hierarchical summaries: when too many live level-0 segments, fold the oldest into one level-1."""
        live = [s for s in self.store.segments(conv) if s["level"] == 0]
        if len(live) <= self.fold_after:
            return
        grp = live[:self.fold_n]
        text = f"m{grp[0]['first']}-m{grp[-1]['last']}: " + self.ex.fold([s["text"] for s in grp])
        with self.store.db:
            self.store.db.execute("INSERT INTO segments(conv,level,first,last,text,tokens,version) VALUES(?,?,?,?,?,?,?)",
                                  (conv, 1, grp[0]["first"], grp[-1]["last"], text, self.store.count(text), v))
            self.store.db.executemany("UPDATE segments SET folded=1 WHERE id=?", [(s["id"],) for s in grp])


# ------------------------------------------------------------------ observer
class Policy:
    """Predictive thresholds on the *usable* context = engine context - reserved generation budget - margin.
    Starting values from the user's proposal, not measured optima."""
    STATES = ("normal", "prepare", "compress", "rebase_prepare", "protect")

    def __init__(self, ctx, reserve_gen=1024, margin=64, prepare=0.60, compress=0.75, rebase=0.85, protect=0.90, target=0.45):
        self.usable = ctx - reserve_gen - margin
        self.th = (prepare, compress, rebase, protect)
        self.target = target   # a rebased prompt starts at most this full, so it can grow again before the next rebase

    def state(self, tokens):
        f = tokens / self.usable
        s = "normal"
        for name, t in zip(self.STATES[1:], self.th):
            if f >= t:
                s = name
        return s, f


# ------------------------------------------------------------------ context builder + retriever
def count_messages(msgs, count=approx_tokens):
    return sum(count(m["content"]) + 4 for m in msgs)


class ContextBuilder:
    def __init__(self, store, mem_share=0.5, recall_k=3, recall_tokens=360, excerpt_tokens=120, recall_min_words=2):
        self.store = store
        self.recall_min_words = recall_min_words
        self.mem_share, self.recall_k, self.recall_tokens, self.excerpt_tokens = mem_share, recall_k, recall_tokens, excerpt_tokens

    def memory_block(self, conv, version, budget, mode="typed"):
        """Deterministic text for a memory version (same version + budget -> same tokens, so the engine's prefix
        reuse holds until the next rebase). mode: typed | summary (segment summaries only, the baseline)."""
        segs = [s for s in self.store.segments(conv, live_only=False) if self._seg_at(s, version)]
        _, wm = self._version_wm(conv, version)
        head = (f"[Memory of the earlier conversation, version {version}: messages m1-m{wm} are condensed here; "
                f"the messages after them follow verbatim. [mN] = source message; originals can be recalled.]")
        lines, used, report = [head], self.store.count(head), {"dropped": {}, "pinned_overflow": 0}
        if mode == "typed":
            items = sorted(self.store.items(conv, version=version), key=lambda it: (TYPES[it["type"]]["prio"], -it["hits"], it["id"]))
            last_type = None
            for it in items:
                if TYPES[it["type"]]["policy"] == "drop":
                    continue
                line = f"- {render_item_text(it)} [{' '.join('m%d' % r for r in it['refs'][:4])}]"
                n = self.store.count(line)
                if used + n > budget and not it["pinned"]:
                    report["dropped"][it["type"]] = report["dropped"].get(it["type"], 0) + 1
                    continue
                if used + n > budget:
                    report["pinned_overflow"] += 1   # constraints / decisions are never dropped; the caller sees this
                if it["type"] != last_type:
                    lines.append(it["type"].replace("_", " ").capitalize() + "s:")
                    last_type = it["type"]
                lines.append(line)
                used += n
        if segs:
            lines.append("Earlier discussion:")
            for s in segs:
                line = "- " + s["text"]
                n = self.store.count(line)
                if used + n > budget:
                    report["dropped"]["summary"] = report["dropped"].get("summary", 0) + 1
                    continue
                lines.append(line)
                used += n
        if any(report["dropped"].values()):
            lines.append(f"(More in the archive: {', '.join(f'{v} {k}' for k, v in report['dropped'].items())}.)")
        return "\n".join(lines), report

    def _version_wm(self, conv, version):
        r = self.store.db.execute("SELECT version, watermark FROM versions WHERE conv=? AND version=?", (conv, version)).fetchone()
        return r if r else (0, 0)

    def _seg_at(self, s, version):
        return True if version is None else self._seg_live_at(s, version)

    def _seg_live_at(self, s, version):
        r = self.store.db.execute("SELECT version, folded FROM segments WHERE id=?", (s["id"],)).fetchone()
        if r[0] > version:
            return False
        if not r[1]:
            return True
        # folded: live at `version` only if the fold happened later
        f = self.store.db.execute("SELECT MIN(version) FROM segments WHERE conv=(SELECT conv FROM segments WHERE id=?) "
                                  "AND level=? AND first<=? AND last>=?", (s["id"], s["level"] + 1, s["first"], s["last"])).fetchone()[0]
        return f is None or f > version

    def recall(self, conv, query, before, touch=True):
        """Archive recall for one turn: matching memory items (incl. superseded/episodic) and original messages
        older than `before`, as short verbatim excerpts with refs."""
        out, used = [], 0
        if len(words(query) - STOPW) < self.recall_min_words:
            return out   # "carry on", "next item please": nothing to look up
        iids = self.store.search_items(conv, query, k=self.recall_k * 2)
        all_items = {it["id"]: it for it in self.store.items(conv, status=None)}
        for i in iids:
            it = all_items.get(i)
            if not it:
                continue
            line = f"- ({it['type']}{', superseded' if it['status'] != 'active' else ''}) {render_item_text(it)} [{' '.join('m%d' % r for r in it['refs'][:4])}]"
            n = self.store.count(line)
            if used + n > self.recall_tokens // 2:
                break
            out.append(line)
            used += n
        if touch:   # usefulness: recalled items rank higher in later memory versions
            self.store.hit(iids[:self.recall_k])
        for seq in self.store.search_messages(conv, query, before=before, k=self.recall_k):
            m = self.store.message(conv, seq)
            ex = excerpt(m["content"], query, self.excerpt_tokens)
            line = f"- [m{seq}] {m['role']}: {ex}"
            n = self.store.count(line)
            if used + n > self.recall_tokens:
                break
            out.append(line)
            used += n
        return out


STOPW = set("what which where when how did does the and for was were are you about now with this that from please next "
            "can look any news again carry step item check".split())


def excerpt(text, query, tokens):
    """The sentences of `text` that share most words with the query, in order, up to ~tokens."""
    ss = sentences(text)
    q = words(query)
    ranked = sorted(range(len(ss)), key=lambda i: -len(words(ss[i]) & q))
    keep, n = set(), 0
    for i in ranked:
        c = approx_tokens(ss[i])
        if n + c > tokens and keep:
            break
        keep.add(i)
        n += c
    return " ".join(ss[i] for i in sorted(keep))


# ------------------------------------------------------------------ session: what a harness talks to
class Session:
    """One conversation's working context. The harness appends turns and asks for the prompt of the next request;
    the steward runs when the harness gives it time (opportunistic) or inline when the prompt would not fit
    (synchronous fallback, counted). Between rebases the prompt only grows at the end (sticky base), so the engine
    keeps reusing its cached prefix / live state."""

    def __init__(self, store, conv, system, policy, steward=None, builder=None, mode="typed", recall=True, count=None):
        self.store, self.conv, self.system, self.policy = store, conv, system, policy
        self.steward = steward or Steward(store)
        self.builder = builder or ContextBuilder(store)
        self.mode, self.use_recall = mode, recall
        self.count = count or (lambda msgs: count_messages(msgs, store.count))
        self.base = None          # (version, memory text, tail_from seq) or None = full history
        self.injected = {}        # seq -> recalled excerpts pinned to that user turn (kept: prefix stays stable)
        self.events = []

    def add(self, role, content):
        return self.store.append(self.conv, role, content)

    def _render(self, base, upto=None):
        msgs = [{"role": "system", "content": self.system}]
        first = 1
        if base:
            msgs.append({"role": "user", "content": base[1]})
            first = base[2]
        for m in self.store.messages(self.conv, first, upto):
            c = m["content"]
            if m["seq"] in self.injected:
                c = "[Recalled from earlier in this conversation:\n" + "\n".join(self.injected[m["seq"]]) + "]\n\n" + c
            msgs.append({"role": m["role"], "content": c})
        return msgs

    def fresh_tail_cutoff(self, keep_tokens):
        """The last seq the steward may digest: everything except the newest keep_tokens of messages (whole turns)."""
        ms = self.store.messages(self.conv)
        n, cut = 0, len(ms)
        for i in range(len(ms) - 1, -1, -1):
            n += ms[i]["tokens"]
            if n > keep_tokens:
                break
            cut = i
        while cut > 0 and ms[cut - 1]["role"] != "assistant" and cut < len(ms):   # start the tail on a user turn
            cut -= 1
        return ms[cut - 1]["seq"] if cut > 0 else 0

    def background(self, tail_tokens):
        """One unit of steward work if the observer says it is time (call when the GPU/CPU has spare capacity)."""
        st, f = self.policy.state(self.count(self._render(self.base)))
        if st == "normal":
            return None
        cutoff = self.fresh_tail_cutoff(tail_tokens)
        if st in ("prepare", "compress") and sum(m["tokens"] for m in self.steward.pending(self.conv, cutoff)) < self.steward.segment_tokens:
            return None   # wait for a whole segment: fewer, larger versions; from rebase_prepare on, digest everything
        if st == "prepare":
            return None   # 60 %: only look (pending size is the observation); no new version yet
        v = self.steward.step(self.conv, cutoff)
        if v:
            self.events.append({"ev": "steward", "state": st, "fill": round(f, 3), "version": v})
        return v

    def preview(self, question):
        """The prompt the next request would get if `question` were the newest user turn, without storing anything
        (evaluation)."""
        msgs = self._render(self.base) + [{"role": "user", "content": question}]
        if self.use_recall and self.base and self.mode == "typed":
            r = self.builder.recall(self.conv, question, before=self.base[2], touch=False)
            if r:
                msgs[-1]["content"] = "[Recalled from earlier in this conversation:\n" + "\n".join(r) + "]\n\n" + question
        return msgs

    def prompt(self, tail_tokens, sync_ok=True):
        """Messages for the next request (call after appending the newest user turn). Switches base only here,
        at a turn boundary, when the observer reaches 'protect' (or the prompt would not fit at all)."""
        last = self.store.last_seq(self.conv)
        if self.use_recall and self.base and self.mode == "typed" and last not in self.injected:
            q = self.store.message(self.conv, last)
            if q and q["role"] == "user":
                r = self.builder.recall(self.conv, q["content"], before=self.base[2])
                if r:
                    self.injected[last] = r
        msgs = self._render(self.base)
        n = self.count(msgs)
        st, f = self.policy.state(n)
        if st != "protect":
            return msgs
        cutoff = self.fresh_tail_cutoff(tail_tokens)
        v, wm = self.store.version(self.conv)
        if wm < cutoff:   # the steward is behind: digest the rest now (synchronous; what opportunistic work avoids)
            if not sync_ok:
                return msgs
            self.events.append({"ev": "sync_steward", "fill": round(f, 3), "behind": cutoff - wm})
            self.steward.step(self.conv, cutoff)
            v, wm = self.store.version(self.conv)
        if v == 0:
            return msgs
        mem_budget = int(self.policy.usable * self.policy.target * self.builder.mem_share)
        text, rep = self.builder.memory_block(self.conv, v, mem_budget, mode=self.mode)
        new = (v, text, wm + 1)
        out = self._render(new)
        n2 = self.count(out)
        self.events.append({"ev": "rebase", "version": v, "from_tokens": n, "to_tokens": n2, "tail_from": wm + 1,
                            "dropped": rep["dropped"], "pinned_overflow": rep["pinned_overflow"]})
        self.base = new
        return out
