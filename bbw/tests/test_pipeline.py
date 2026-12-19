"""End-to-end and adversarial tests on FICTIONAL stories with scripted agent answers.
No network or model needed. Each adversarial test tries to trick one gate."""
import json
import urllib.error

import pytest

from conftest import ROOT, run_story
from stories import A1, A2, A3, S1, S2, S3


def test_demo_story_end_to_end(env, monkeypatch):
    out, st, conn, sid, E, _ = run_story(S1, A1, monkeypatch)
    assert out == [(sid, "uncertain r1")], out
    ids = {f["id"] for f in st["findings"]}
    assert ids == {"f1", "f2", "f3", "f4", "f6", "f7", "k1"}, ids
    assert [f["id"] for f in st["overruled"]] == ["f5"]      # backed by an exact article excerpt
    html = (env / "site" / "s" / sid / "index.html").read_text()
    assert "Not affiliated with" in html and "/100" not in html
    assert S1["text"].splitlines()[0] not in html            # never the full original
    api = json.loads((env / "site" / "api" / "articles" / f"{sid}.json").read_text())
    assert all(c["sentences"] for c in api["claims"])
    assert api["evidence"][0]["authority"] and "doc_date" in api["evidence"][0]

    # the BBC corrects the story -> new BBW revision, logged on Our own goals, old one kept
    from bbw import ingest
    ingest.add_manual(S1["url"], "Council moves to fortnightly bin collections",
                      S1["text"].replace("Fly-tipping in the town has soared in recent years.\n", ""))
    conn.execute("UPDATE stories SET bbc_version=2, state='queued' WHERE id=?", (sid,))
    conn.commit()
    from bbw import newsroom
    assert newsroom.analyse(conn)[0][1].endswith("r2")
    goals = json.loads((env / "site" / "own-goals.json").read_text())
    assert goals[-1]["rev"] == 2 and "BBC article changed" in goals[-1]["reason"]
    assert (env / "site" / "s" / sid / "r1.html").exists()


@pytest.mark.parametrize("story,answers,status", [(S2, A2, "published"), (S3, A3, "disagreement")])
def test_other_demos(env, monkeypatch, story, answers, status):
    out, st, *_ = run_story(story, answers, monkeypatch)
    assert out[0][1] == f"{status} r1", (out, st and st["log"])


# ---- 1. claims must be grounded in the original sentences ------------------------------
def test_invented_claims_are_not_usable(env, monkeypatch):
    def tweak(a, E):
        a["reader"]["claims"] += [
            {"id": "x1", "sentences": [], "text": "The council will close three libraries", "type": "fact", "check_worthy": 2},
            {"id": "x2", "sentences": ["s2"], "text": "The council will close three libraries", "type": "fact", "check_worthy": 2},
            {"id": "x3", "sentences": ["s2"], "text": "Collections move to every two weeks to save £9m", "type": "fact", "check_worthy": 2},
            {"id": "x4", "sentences": ["s3"], "text": "Rubbish will pile up in the streets", "type": "prediction",
             "attributed_to": "Mayor Smith", "check_worthy": 0}]
        a["writer"]["sentences"].append({"text": "The council will also close three libraries.", "from": ["x2"]})
    out, st, *_ = run_story(S1, A1, monkeypatch, tweak)
    claims = {c["id"]: c for c in st["claims"]}
    assert not claims["x1"]["grounded"] and "no original sentence" in claims["x1"]["ground_problem"]
    assert not claims["x2"]["grounded"] and "wording" in claims["x2"]["ground_problem"]
    assert not claims["x3"]["grounded"] and "numbers" in claims["x3"]["ground_problem"]
    assert not claims["x4"]["grounded"] and "Mayor Smith" in claims["x4"]["ground_problem"]
    assert not any("libraries" in s["text"] for s in st["rewrite_checked"]["sentences"])   # G7


def test_claim_checker_model_can_reject(env, monkeypatch):
    def tweak(a, E):
        # c2 passes the word test; the Claim Checker says it overstates the sentence
        a["claim_check"] = lambda user: {"checks": [{"n": i, "supported": not ("Fly-tipping" in line), "problem": "overstates"}
                                                    for i, line in enumerate([l for l in user.splitlines() if l[:1].isdigit()], 1)]}
    out, st, *_ = run_story(S1, A1, monkeypatch, tweak)
    c2 = next(c for c in st["claims"] if c["id"] == "c2")
    assert not c2["grounded"] and "claim check" in c2["ground_problem"]
    assert not any(f["id"] == "f1" and f["evidence"] for f in st["findings"])   # its evidence is no longer linkable


# ---- 2. evidence must be relevant to its claim -----------------------------------------
def test_real_snippet_on_wrong_claim_is_rejected(env, monkeypatch):
    def tweak(a, E):
        ev = a["researcher_read"]["evidence"]
        # genuine budget-gap sentence pinned on the fly-tipping claim, labelled as refuting it
        ev.append({"claim": "c2", "doc": E["budget"], "snippet": "The council faces a budget gap of £4.8m in 2026-27.",
                   "label": "REFUTES", "note": "wrong claim"})
        # genuine fly-tipping sentence pinned on the savings claim
        ev.append({"claim": "c1", "doc": E["budget"], "snippet": "Recorded fly-tipping incidents in Fictiontown fell from 1,210 in 2023-24 to 1,150 in 2024-25.",
                   "label": "SUPPORTS", "note": "wrong claim"})
        # the Auditor reuses a verified snippet for a finding about a different claim
        a["auditor"]["findings"][1]["evidence"] = [{"doc": E["budget"], "snippet": "Fortnightly collections are expected to save £1.2m a year."}]
    out, st, conn, sid, E, script = run_story(S1, A1, monkeypatch, tweak)
    gates = [r["gate"] for r in st.get("rejected", [])] if "rejected" in st else []
    api = json.loads((env / "site" / "api" / "articles" / f"{sid}.json").read_text())
    reasons = " ".join(api["audit"]["rejected_reasons"])
    assert "G2b" in reasons or "G2c" in reasons
    f2 = next(f for f in st["findings"] if f["id"] == "f2")
    assert f2["evidence"] == []                                 # G2b: not one of f2's claims


def test_relevance_judge_mismatch_rejects(env, monkeypatch):
    def tweak(a, E):
        a["relevance"] = lambda user: {"checks": [{"n": i, "relation": "IRRELEVANT"} for i in range(1, 10)]}
    out, st, *_ = run_story(S1, A1, monkeypatch, tweak)
    api_ev = [f for f in st["findings"] if f["evidence"]]
    assert api_ev == []
    assert out[0][1].split()[0] in ("uncertain", "withheld")    # nothing verified -> never a confident publication


# ---- 3. Skeptic overturns need verified support ------------------------------------------
def test_unsupported_overturn_only_weakens(env, monkeypatch):
    def tweak(a, E):
        a["skeptic"]["reviews"].append({"finding": "f6", "verdict": "overturned", "argument": "I just disagree."})
        a["skeptic"]["reviews"] = [r for r in a["skeptic"]["reviews"] if not (r["finding"] == "f6" and r["verdict"] == "upheld")]
    out, st, *_ = run_story(S1, A1, monkeypatch, tweak)
    f6 = next(f for f in st["findings"] if f["id"] == "f6")
    assert f6["skeptic"]["verdict"] == "weakened" and "not backed" in f6["skeptic"]["note"]
    assert f6["confidence"] == "medium"


def test_judge_can_refuse_an_overturn(env, monkeypatch):
    out, st, *_ = run_story(S1, A1, monkeypatch, lambda a, E: a.update(rebuttal=lambda u: {"checks": [{"n": 1, "rebuts": False, "why": "the verb still signals doubt"}]}))
    assert st["overruled"] == []
    f5 = next(f for f in st["findings"] if f["id"] == "f5")
    assert f5["skeptic"]["verdict"] == "weakened" and "rebuttal judge" in f5["skeptic"]["note"]


def test_fake_article_excerpt_cannot_overturn(env, monkeypatch):
    def tweak(a, E):
        for r in a["skeptic"]["reviews"]:
            if r["finding"] == "f5":
                r["article_excerpt"] = "Jane Doe said the change was fair"      # not in the article
    out, st, *_ = run_story(S1, A1, monkeypatch, tweak)
    assert st["overruled"] == []


# ---- unverified facts must stay credited to the original report -------------------------
def test_unverified_fact_needs_attribution(env, monkeypatch):
    def tweak(a, E):
        a["reader"]["claims"].append({"id": "c9", "sentences": ["s6"], "text": "The change could lead to more rats",
                                      "type": "fact", "check_worthy": 1})
        a["writer"]["sentences"].append({"text": "The change could lead to more rats.", "from": ["c9"]})
        a["writer"]["sentences"].append({"text": "The change could bring more rats, campaigners said.", "from": ["c9"]})
    out, st, *_ = run_story(S1, A1, monkeypatch, tweak)
    texts = [s["text"] for s in st["rewrite_checked"]["sentences"]]
    assert "The change could lead to more rats." not in texts
    assert "The change could bring more rats, campaigners said." in texts


# ---- 4. redirects must stay on the allowlist ---------------------------------------------
def test_redirect_off_allowlist_is_refused(env, monkeypatch):
    import http.server, threading
    from bbw import research

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/go":
                self.send_response(302); self.send_header("Location", f"http://localhost:{port}/x"); self.end_headers()
            else:
                self.send_response(200); self.end_headers(); self.wfile.write(b"secret")
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(research, "ALLOWED_HOSTS", {f"127.0.0.1:{port}"})
    assert research._get(f"http://127.0.0.1:{port}/x")[0] == b"secret"      # allowlisted host works
    with pytest.raises(research.NotAllowed):
        research._get(f"http://127.0.0.1:{port}/go")                          # redirect to localhost refused
    srv.shutdown()


def test_decompose_counts():
    from bbw.decompose import decompose
    d = decompose("Fury as council axes collections", S1["text"])
    assert d["counts"]["sentences"] == 6
    assert "soared" in d["sentences"][3]["loaded"]
    assert "claimed" in d["sentences"][2]["loaded_say"]


def test_one_robots_policy_for_both_fetch_paths(env, monkeypatch):
    monkeypatch.delenv("BBW_ALSO_RESPECT", raising=False)
    from bbw import ingest, policy, research
    assert policy.agents() == ["BBW-research", "Claude-User", "ClaudeBot"]      # autonomous default
    ingest.user_requested()
    assert policy.agents() == ["BBW-research", "Claude-User"]
    assert research.policy is policy and ingest.policy is policy               # evidence and BBC share it
    monkeypatch.setenv("BBW_ALSO_RESPECT", "SomeBot")
    assert policy.agents() == ["BBW-research", "Claude-User", "SomeBot"]       # env can add, not remove


def test_fetch_mode_crosses_processes(env, monkeypatch):
    import subprocess, sys
    monkeypatch.setenv("BBW_FETCH_MODE", "user_requested")
    monkeypatch.delenv("BBW_ALSO_RESPECT", raising=False)
    out = subprocess.run([sys.executable, "-c", "from bbw import policy; print(policy.agents())"],
                         capture_output=True, text=True, cwd=str(ROOT)).stdout
    assert "ClaudeBot" not in out and "Claude-User" in out


def test_small_model_answer_shapes_still_ground(env, monkeypatch):
    # local models write "S3" or 3 for sentence ids and "1"/"true" strings in the claim check
    def tweak(a, E):
        for c in a["reader"]["claims"]:
            c["sentences"] = [r.upper() if i % 2 else int(r[1:]) for i, r in enumerate(c["sentences"])] \
                if all(r.startswith("s") for r in c["sentences"]) else c["sentences"]
        a["claim_check"] = lambda user: {"checks": [{"n": str(i), "supported": "true"}
                                                    for i in range(1, sum(l[:1].isdigit() for l in user.splitlines()) + 1)]}
    out, st, *_ = run_story(S1, A1, monkeypatch, tweak)
    assert sum(c["grounded"] for c in st["claims"]) >= 3


def test_report_lists_why_claims_failed(env, monkeypatch, capsys):
    def tweak(a, E):
        a["reader"]["claims"].append({"id": "x2", "sentences": ["s2"], "text": "The council will close three libraries",
                                      "type": "fact", "check_worthy": 2})
    out, st, *_ = run_story(S1, A1, monkeypatch, tweak)
    from bbw import report
    report.main()
    txt = capsys.readouterr().out
    assert "rejected x1: claim not grounded: G10 claim wording not in its sentences" in txt
    assert "claim x2 cites ['s2']" in txt and "status:" in txt


def test_reader_citing_sentence_text_is_matched_to_ids(env, monkeypatch):
    # Bonsai pasted the verbatim sentence instead of "s3"; it must be matched, and invented text must not be
    from bbw import gates
    from bbw.decompose import decompose
    doc = decompose("A headline here", "The council will cut collections. It says this saves £1.2m a year. Residents object.")
    s2 = doc["sentences"][1]
    assert gates.resolve_ref(doc, s2["text"]) == [s2["id"]]
    assert gates.resolve_ref(doc, f"[{s2['id']}] {s2['text']}") == [s2["id"]]
    assert gates.resolve_ref(doc, "\u201cIt says this saves \u00a31.2m a year\u201d") == [s2["id"]]
    assert gates.resolve_ref(doc, "The council will cut collections. It says this saves £1.2m a year.") == \
        [doc["sentences"][0]["id"], s2["id"]]
    assert gates.resolve_ref(doc, "The mayor resigned over the plan.") == []
    assert gates.resolve_ref(doc, "S2") == ["s2"]

    def tweak2(a, E):
        for c in a["reader"]["claims"]:
            c["sentences"] = [f"[{r}] placeholder" for r in c["sentences"]]
    out, st, *_ = run_story(S1, A1, monkeypatch, tweak2)
    assert sum(c["grounded"] for c in st["claims"]) >= 3


def test_named_rerun_is_a_fresh_analysis(env, monkeypatch):
    from bbw import newsroom
    out, st, conn, sid, E, script = run_story(S1, A1, monkeypatch)
    from bbw.util import RUNS
    calls_before = sum(1 for _ in open(RUNS / "usage.jsonl"))
    out2 = newsroom.analyse(conn, ids=[sid])
    assert out2[0][1].endswith("r2")
    reason = conn.execute("SELECT reason FROM publications WHERE story=? AND rev=2", (sid,)).fetchone()[0]
    assert reason == "re-analysed after a change to BBW's own checks"
    assert sum(1 for _ in open(RUNS / "usage.jsonl")) > calls_before   # asked again, not the old state re-gated
