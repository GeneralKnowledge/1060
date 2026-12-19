"""The newsroom's agents. Each is a function state -> partial state update.
Model calls go through llm.get_backend(); everything checkable is checked here."""
import json, os

from . import gates, prompts, research, taxonomy
from .decompose import decompose
from .ingest import load
from .llm import BackendError, get_backend
from .util import RUNS, norm, now

LEVELS = ["low", "medium", "high"]


def _log(state, agent, msg):
    return state.get("log", []) + [{"t": now(), "agent": agent, "msg": msg}]


def _article_block(state, numbered=True):
    d = state["doc"]
    lines = [f"[h] HEADLINE: {d['headline']['text']}"]
    if d.get("standfirst"):
        lines.append(f"[sf] STANDFIRST: {d['standfirst']['text']}")
    for s in d["sentences"]:
        hints = []
        if s["loaded"] or s["loaded_say"]:
            hints.append("lexicon:" + ",".join(s["loaded"] + s["loaded_say"]))
        if s["speculative"]:
            hints.append("speculative:" + ",".join(s["speculative"]))
        lines.append(f"[{s['id']}] {s['text']}" + (f"   <{'; '.join(hints)}>" if hints else ""))
    return "\n".join(lines)


def _ask(state, role, system, user):
    spent = sum(c.get("cost_usd") or 0 for c in state.get("calls", []))
    cap = float(os.environ.get("BBW_MAX_COST_USD_PER_STORY", "2.00"))
    if spent >= cap:
        raise BackendError(f"story cost cap reached: ${spent:.2f} of ${cap:.2f} before {role}", permanent=True)
    be = get_backend()
    out, meta = be.ask(role, system, user)
    calls = state.get("calls", []) + [{"role": role, **meta}]
    _usage_log(state.get("story_id"), role, meta)
    return out, calls


def _usage_log(story, role, meta):
    """One line per model call: runs/usage.jsonl (per agent and story; summed by `bbw usage`)."""
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(RUNS / "usage.jsonl", "a") as f:
        f.write(json.dumps({"t": now(), "story": story, "role": role, **meta}) + "\n")


# 1. Reader --------------------------------------------------------------------
def reader(state):
    meta, v, text = load(state["story_id"])
    doc = decompose(meta.get("headline", ""), text, meta.get("standfirst", ""))
    st = {**state, "doc": doc, "version": v["n"], "url": meta["url"]}
    out, calls = _ask(st, "reader", prompts.READER.replace("{registry}", taxonomy.prompt_block()), _article_block(st))
    claims, mapped = [], 0
    for c in out.get("claims", [])[:12]:
        if not isinstance(c, dict) or not c.get("id"):
            continue
        raw = c.get("sentences") or c.get("cites") or []
        refs = [i for r in (raw if isinstance(raw, list) else [raw]) for i in gates.resolve_ref(doc, r)]
        mapped += sum(gates.sentence_ref(r) not in refs for r in (raw if isinstance(raw, list) else [raw]))
        c = {**c, "sentences": list(dict.fromkeys(refs))}
        ok, why = gates.claim_grounded(doc, c, text)
        claims.append({**c, "grounded": ok, "ground_problem": why})
    # independent model check, on the mechanically grounded claims only
    todo = [c for c in claims if c["grounded"]]
    if todo:
        lines = []
        for i, c in enumerate(todo, 1):
            src = " / ".join(gates.target_text(doc, r) for r in c["sentences"])
            lines.append(f"{i}. CLAIM ({c.get('type')}"
                         f"{', attributed to ' + c['attributed_to'] if c.get('attributed_to') else ''}): {c.get('text')}\n"
                         f"   ORIGINAL: {src}")
        chk, calls = _ask({**st, "calls": calls}, "claim_check", prompts.CLAIM_CHECK, "\n".join(lines))
        checks = [x for x in (chk.get("checks") or []) if isinstance(x, dict)]
        if len(checks) == len(todo) and not any("n" in x for x in checks):
            checks = [{**x, "n": i} for i, x in enumerate(checks, 1)]      # answered in order, unnumbered
        checks = [{**x, "n": gates.as_int(x.get("n"))} for x in checks]
        bad = {x["n"]: x.get("problem") or "not supported" for x in checks if gates.as_bool(x.get("supported")) is False}
        seen = {x["n"] for x in checks if gates.as_bool(x.get("supported")) is not None}
        for i, c in enumerate(todo, 1):
            if i in bad or i not in seen:
                c["grounded"], c["ground_problem"] = False, f"claim check: {bad.get(i, 'not checked')}"
    full = " ".join([doc["headline"]["text"], text])
    cls, cls_problems = taxonomy.classify(out, full, meta.get("areas") or [])
    n_ok = sum(c["grounded"] for c in claims)
    log = _log(state, "reader", f"v{v['n']}: {len(doc['sentences'])} sentences, {len(claims)} claims, "
               f"{n_ok} grounded in the original" + (f" ({mapped} cited sentences given as text, matched to ids)" if mapped else "") +
               f"; {cls['primary_category']} / {', '.join(cls['areas'])}")
    for p in cls_problems:
        log.append({"t": now(), "agent": "reader", "msg": "classification: " + p})
    return {"doc": doc, "version": v["n"], "url": meta["url"], "claims": claims, "calls": calls,
            "classification": cls, "section": cls["primary_category"], "source": meta.get("source_id"),
            "rejected": state.get("rejected", []) + [{"gate": c["ground_problem"].split(":")[0], "item": c}
                                                     for c in claims if not c["grounded"]],
            "log": log}


def grounded(state):
    return [c for c in state.get("claims", []) if c.get("grounded")]


# 2. Researcher ----------------------------------------------------------------
def _claims_block(claims):
    return "\n".join(f"[{c['id']}] ({c.get('type')}, worthy={c.get('check_worthy')}"
                     f"{', by ' + c['attributed_to'] if c.get('attributed_to') else ''}) {c.get('text')}"
                     f" | to settle: {c.get('question')}" for c in claims)


def _read_evidence(state, docs, claims, role):
    blocks = []
    for d in docs:
        q = " ".join(c.get("text", "") + " " + (c.get("question") or "") for c in claims)
        meta, ps = research.passages(d["id"], q, k=4)
        if ps:
            blocks.append(f"DOC {d['id']} | {meta['title']} | {meta.get('authority')} | {meta['url']}\n" + "\n---\n".join(ps))
    if not blocks:
        return [], state.get("calls", [])
    user = "CLAIMS:\n" + _claims_block(claims) + "\n\nPASSAGES:\n" + "\n\n".join(blocks)
    out, calls = _ask(state, role, prompts.RESEARCHER_READ, user)
    return out.get("evidence", []), calls


def judge_relevance(state, items, claims):
    """G2 (exists) + pre-filter + an independent Relevance Judge. An item survives only if the
    judge's relation matches the one claimed. Returns (kept, rejected, calls)."""
    by_c = {c["id"]: c for c in claims}
    exists, bad = gates.g2_evidence(items)
    rejected = [{"gate": "G2", "item": b} for b in bad]
    cand = []
    for e in exists:
        c = by_c.get(e.get("claim"))
        if e.get("claim") == "context":
            cand.append((e, None))
        elif not c:
            rejected.append({"gate": "G2b evidence names an unknown or ungrounded claim", "item": e})
        elif not gates.shares_content(e["snippet"], " ".join([c.get("text", ""), c.get("question") or ""] +
                                                              [gates.target_text(state["doc"], r) for r in c.get("sentences", [])])):
            rejected.append({"gate": "G2b snippet shares nothing with its claim", "item": e})
        else:
            cand.append((e, c))
    calls = state.get("calls", [])
    if not cand:
        return [], rejected, calls
    head = state["doc"]["headline"]["text"]
    lines = [f"{i}. CLAIM: {c['text'] if c else 'background for the story: ' + head}\n   SNIPPET: {e['snippet']}"
             for i, (e, c) in enumerate(cand, 1)]
    out, calls = _ask(state, "relevance", prompts.RELEVANCE, "\n".join(lines))
    rel = {x.get("n"): (x.get("relation") or "").upper() for x in out.get("checks", [])}
    kept = []
    for i, (e, c) in enumerate(cand, 1):
        want = (e.get("label") or "").upper()
        got = rel.get(i, "MISSING")
        if got == want or (e.get("claim") == "context" and got in ("CONTEXT", "SUPPORTS", "REFUTES")):
            kept.append({**e, "judge": got})
        else:
            rejected.append({"gate": f"G2c relevance judge said {got}, researcher said {want}", "item": e})
    return kept, rejected, calls


def researcher(state):
    claims = [c for c in grounded(state) if c.get("check_worthy", 0) >= 1]
    cls = state.get("classification") or {}
    cat, nations = cls.get("primary_category", ""), cls.get("nations") or ["uk"]
    user = (f"HEADLINE: {state['doc']['headline']['text']}\nSUBJECT: {cat}; NATIONS: {', '.join(nations)}"
            f"\nCLAIMS:\n{_claims_block(claims)}")
    plan, calls = _ask(state, "researcher_plan",
                       prompts.RESEARCHER_PLAN.replace("{tools}", research.tools_block(cat, nations)), user)
    logs = []
    docs = research.run_queries(plan.get("queries", []), logs.append)
    st = {**state, "calls": calls}
    picked, calls = _read_evidence(st, docs, claims, "researcher_read")
    good, rejected, calls = judge_relevance({**st, "calls": calls}, picked, claims)
    msg = (f"{len(plan.get('queries', []))} searches, {len(docs)} documents, {len(good)} snippets kept"
           f", {len(rejected)} rejected (exists/relevance)" + (f"; {'; '.join(logs)}" if logs else ""))
    return {"evidence": good, "evidence_docs": [d["id"] for d in docs],
            "rejected": state.get("rejected", []) + rejected,
            "calls": calls, "log": _log(state, "researcher", msg)}


# 3. Auditor -------------------------------------------------------------------
def _evidence_block(evidence):
    return "\n".join(f"- {e['claim']} {e['label']} {e['doc']}: \"{e['snippet']}\"" for e in evidence) or "(none found)"


def auditor(state):
    user = ("ARTICLE:\n" + _article_block(state) + "\n\nCLAIMS:\n" + _claims_block(grounded(state)) +
            "\n\nEVIDENCE (verified snippets):\n" + _evidence_block(state["evidence"]) +
            f"\n\nCOUNTS: {json.dumps(state['doc']['counts'])}")
    out, calls = _ask(state, "auditor", prompts.AUDITOR, user)
    kept, rejected = [], []
    for f in out.get("findings", []):
        if not isinstance(f, dict):
            rejected.append({"gate": "schema: finding is not an object", "item": f})
            continue
        f = {**f, "assessment": gates.assessment_kind(f.get("assessment")),
             "polarity": str(f.get("polarity") or "").strip().lower() or f.get("polarity")}
        if f.get("assessment") not in gates.ASSESSMENTS:
            rejected.append({"gate": f"schema: assessment {str(f.get('assessment'))[:30]!r}", "item": f})
            continue
        if not gates.g1_excerpt(state["doc"], f):
            rejected.append({"gate": "G1", "item": f})
            continue
        gids = {c["id"] for c in grounded(state)}
        f["claims"] = [c for c in (f.get("claims") or []) if c in gids]
        ev, bad = gates.linked_evidence(f, state["evidence"])
        rejected += [{"gate": "G2b evidence not verified for this finding's claims", "item": b} for b in bad]
        f["evidence"] = ev
        if f["assessment"] in ("evidence", "context") and f.get("polarity") == "problem" and not ev:
            # a factual or context problem needs evidence; keep it only as an open question
            f["label"], f["confidence"] = "NOT_ENOUGH_INFO", "low"
            f["uncertain"] = (f.get("uncertain") or "") + " (no verified evidence: open question only)"
        kept.append(f)
    return {"findings": kept, "rejected": state.get("rejected", []) + rejected, "calls": calls,
            "log": _log(state, "auditor", f"{len(kept)} findings kept, {len(rejected)} rejected")}


# 4. Skeptic -------------------------------------------------------------------
def skeptic(state):
    fblock = json.dumps([{k: f.get(k) for k in ("id", "assessment", "polarity", "target", "excerpt",
                                                 "finding", "label", "severity", "confidence", "evidence")}
                         for f in state["findings"]], ensure_ascii=False, indent=1)
    user = ("ARTICLE:\n" + _article_block(state) + "\n\nEVIDENCE:\n" + _evidence_block(state["evidence"]) +
            "\n\nAUDITOR FINDINGS:\n" + fblock)
    out, calls = _ask(state, "skeptic", prompts.SKEPTIC, user)
    logs = []
    extra_docs = research.run_queries(out.get("searches", [])[:3], logs.append) if out.get("searches") else []
    st = {**state, "calls": calls}
    counter = []
    if extra_docs:
        counter, calls = _read_evidence(st, extra_docs, grounded(state), "skeptic_read")
        counter, rej, calls = judge_relevance({**st, "calls": calls}, counter, grounded(state))
    reviews = {r.get("finding"): r for r in out.get("reviews", [])}
    pool = state["evidence"] + counter            # verified + relevance-checked counter-evidence
    pool_keys = {(e["doc"], norm(e["snippet"])) for e in pool} | {(e["doc"], norm(e["snippet"])) for e in counter}
    # 1) collect overturn claims with checkable support
    asks = []
    for f in state["findings"]:
        r = reviews.get(f["id"])
        if not r or r.get("verdict") != "overturned":
            continue
        ce, _ = gates.g2_evidence(r.get("counter_evidence"))
        ce = [e for e in ce if (e["doc"], norm(e["snippet"])) in pool_keys or e["doc"] in {d["id"] for d in extra_docs}]
        ex = r.get("article_excerpt")
        ex_ok = bool(ex) and f["assessment"] in gates.TEXT_ONLY and any(
            gates.g1_excerpt(state["doc"], {"excerpt": ex, "target": t})
            for t in ["h", "sf"] + [x["id"] for x in state["doc"]["sentences"]])
        support = [f"EVIDENCE {e['doc']}: {e['snippet']}" for e in ce] + ([f"ARTICLE: {ex}"] if ex_ok else [])
        if support:
            asks.append((f, r, ce, ex if ex_ok else None, support))
        else:
            r["verdict"] = "weakened"
            r["note"] = "overturn not backed by verified evidence or article text"
    if asks:
        lines = [f"{i}. FINDING ({f['assessment']}): {f.get('finding')}\n   OFFERED AGAINST IT: " + " | ".join(sup)
                 for i, (f, r, ce, ex, sup) in enumerate(asks, 1)]
        jr, calls = _ask({**state, "calls": calls}, "rebuttal", prompts.REBUTTAL, "\n".join(lines))
        verdicts = {x.get("n"): x for x in jr.get("checks", [])}
        for i, (f, r, ce, ex, sup) in enumerate(asks, 1):
            v = verdicts.get(i, {})
            r["counter_evidence"], r["article_excerpt"] = ce, ex
            if v.get("rebuts") is True:
                r["judge"] = v.get("why")
            else:
                r["verdict"] = "weakened"
                r["note"] = f"rebuttal judge: not shown wrong ({v.get('why') or 'no answer'})"
    findings, overruled = [], []
    for f in state["findings"]:
        r = reviews.get(f["id"], {"verdict": "upheld", "argument": "(not reviewed)"})
        ce, _ = gates.g2_evidence(r.get("counter_evidence"))
        f = {**f, "skeptic": {"verdict": r.get("verdict"), "argument": r.get("argument"), "counter_evidence": ce,
                              "article_excerpt": r.get("article_excerpt"), "note": r.get("note"), "judge": r.get("judge")}}
        if r.get("verdict") == "overturned":
            overruled.append(f)
            continue
        if r.get("verdict") == "weakened":
            f["confidence"] = LEVELS[max(0, LEVELS.index(f.get("confidence", "medium")) - 1)]
            if f.get("severity") == "significant":
                f["severity"] = "minor"
        if ce and f.get("label") in ("SUPPORTED", "REFUTED") and any(
                (e["doc"], norm(e["snippet"])) in pool_keys for e in ce):
            f["label"] = "CONFLICTING"
        findings.append(f)
    for i, m in enumerate(out.get("missed_credit", []), 1):
        cf = {"id": f"k{i}", "assessment": "evidence" if "evidence" in m.get("finding", "").lower() else "attribution",
              "polarity": "credit", "target": m.get("target"), "excerpt": m.get("excerpt"),
              "finding": m.get("finding"), "severity": "note", "confidence": "medium",
              "evidence": [], "label": None, "uncertain": "", "skeptic": {"verdict": "added by Skeptic"}}
        if gates.g1_excerpt(state["doc"], cf):
            findings.append(cf)
    return {"findings": findings, "overruled": overruled, "evidence": state["evidence"] + counter, "calls": calls,
            "log": _log(state, "skeptic", f"{len(overruled)} overturned, {len(findings)} stand"
                        + (f"; {'; '.join(logs)}" if logs else ""))}


# 5. Writer --------------------------------------------------------------------
def writer(state):
    fl = [{k: f.get(k) for k in ("id", "assessment", "polarity", "excerpt", "finding", "suggested", "label")}
          for f in state["findings"]]
    user = ("ARTICLE:\n" + _article_block(state) + "\n\nCLAIMS:\n" + _claims_block(grounded(state)) +
            "\n\nEVIDENCE:\n" + _evidence_block(state["evidence"]) +
            "\n\nFINDINGS THAT STAND:\n" + json.dumps(fl, ensure_ascii=False, indent=1))
    allowed = [c["id"] for c in grounded(state)] + sorted({e["doc"] for e in state["evidence"]})
    user += ("\n\nSOURCE IDS YOU MAY CITE in \"from\": " + ", ".join(allowed) +
             ("" if state["evidence"] else "\n(No evidence was found: cite claim ids only. Report every claim as the "
              "original report's, attributed, e.g. \"the BBC reported\" or \"X said\".)"))
    out, calls = _ask(state, "writer", prompts.WRITER, user)
    return {"rewrite": out, "calls": calls, "log": _log(state, "writer", f"{len(out.get('sentences', []))} sentences")}


# 6. Verifier ------------------------------------------------------------------
def verifier(state):
    meta, v, text = load(state["story_id"], state["version"])
    ev_ids = sorted({e["doc"] for e in state["evidence"]})
    rw = state["rewrite"]
    supported = {}
    for e in state["evidence"]:
        if e.get("label") == "SUPPORTS":
            supported.setdefault(e["claim"], set()).add(e["doc"])
    kept, rejected = gates.check_rewrite(rw, state["doc"], grounded(state), ev_ids, text, supported)
    # model check of meaning, on the mechanically clean sentences
    by_c = {c["id"]: c for c in grounded(state)}
    by_e = {}
    for e in state["evidence"]:
        by_e.setdefault(e["doc"], []).append(e["snippet"])
    lines = []
    for i, s in enumerate(kept, 1):
        srcs = [f"{x}: {by_c[x]['text']} ({by_c[x].get('type')}"
                f"{', by ' + by_c[x]['attributed_to'] if by_c[x].get('attributed_to') else ''})"
                if x in by_c else f"{x}: " + " / ".join(by_e.get(x, [])) for x in s.get("from", [])]
        lines.append(f"{i}. {s['text']}\n   sources: " + " | ".join(srcs))
    calls = state.get("calls", [])
    if lines:
        out, calls = _ask(state, "verifier", prompts.VERIFIER, "\n".join(lines))
        bad = {c.get("n"): c.get("problem") for c in out.get("checks", []) if c.get("ok") is False}
        final = []
        for i, s in enumerate(kept, 1):
            if i in bad:
                rejected.append((s, [f"Verifier: {bad[i]}"]))
            else:
                final.append(s)
        kept = final
    hl_ok = gates.check_rewrite({"sentences": [rw.get("headline", {})]}, state["doc"], grounded(state), ev_ids, text, supported)[0]
    return {"rewrite_checked": {"headline": rw.get("headline") if hl_ok else None, "sentences": kept,
                                "changes": [c for c in rw.get("changes", []) if gates.g1_excerpt(
                                    state["doc"], {"excerpt": c.get("original"), "target": _find_target(state["doc"], c.get("original"))})],
                                "uncertain": rw.get("uncertain", [])},
            "rewrite_rejected": [{"sentence": s, "reasons": r} for s, r in rejected], "calls": calls,
            "log": _log(state, "verifier", f"{len(kept)} sentences pass, {len(rejected)} removed"
                        + ("" if hl_ok else "; headline failed")),
            }


def _find_target(doc, excerpt):
    ex = norm(excerpt or "")
    for t in ["h", "sf"] + [s["id"] for s in doc["sentences"]]:
        if ex and ex in norm(gates.target_text(doc, t)):
            return t
    return ""


# 7. Desk (publication decision) -------------------------------------------------
def desk(state):
    rc = state["rewrite_checked"]
    n_all = len(state["rewrite"].get("sentences", [])) or 1
    removed = len(state.get("rewrite_rejected", []))
    reasons = []
    if not rc["headline"]:
        reasons.append("rewrite headline failed the gates")
    if removed / n_all > 0.4:   # more than 40% of the rewrite failed: do not publish it
        reasons.append(f"{removed}/{n_all} rewrite sentences failed the gates")
    if not gates.g6_no_score({"f": state["findings"], "r": rc}):
        reasons.append("G6: an aggregate score appeared")
    labels = [f.get("label") for f in state["findings"] if f["assessment"] == "evidence"]
    worthy = [c["id"] for c in grounded(state) if c.get("check_worthy", 0) >= 2]
    covered = {e["claim"] for e in state["evidence"] if e.get("label") in ("SUPPORTS", "REFUTES")}
    coverage = {"worthy": len(worthy), "with_evidence": sum(c in covered for c in worthy)}
    why = None
    problems = [f for f in state["findings"] if f.get("polarity") == "problem"]
    if reasons:
        status = "withheld"
    elif "CONFLICTING" in labels:
        status = "disagreement"
    elif coverage["worthy"] and coverage["with_evidence"] / coverage["worthy"] < 0.5:
        status, why = "uncertain", "evidence"
        reasons.append(f"evidence found for only {coverage['with_evidence']} of {coverage['worthy']} check-worthy claims")
    elif any(f.get("label") == "NOT_ENOUGH_INFO" for f in problems):
        status, why = "uncertain", "evidence"
    elif any(f.get("confidence") == "low" for f in problems):
        status, why = "uncertain", "confidence"
    else:
        status = "published"
    return {"status": status, "withheld_reasons": reasons, "coverage": coverage, "uncertain_why": why,
            "log": _log(state, "desk", f"decision: {status}" + (f" ({'; '.join(reasons)})" if reasons else ""))}
