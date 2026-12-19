"""Evidence engine driven by the source registry: hosts, robots.txt, devolved sources, site search."""
import http.server, threading

import pytest


def test_registry_decides_hosts(env):
    from bbw import research
    for h in ("www.gov.scot", "www.gov.wales", "www.northernireland.gov.uk", "www.niassembly.gov.uk", "www.ons.gov.uk"):
        assert h in research.ALLOWED_HOSTS
    with pytest.raises(research.NotAllowed):
        research._check_url("https://www.example.com/x")


def test_env_can_only_narrow(env, monkeypatch):
    monkeypatch.setenv("BBW_EVIDENCE_HOSTS", "www.gov.scot,www.example.com")
    from bbw import research
    assert research._registry_hosts() == {"www.gov.scot"}


def test_tools_follow_subject_and_nation(env):
    from bbw import research
    scot = research.tools_block("health", ["scotland"])
    assert "www.publichealthscotland.scot" in scot and "search:scot-gov" in scot and "www.gov.wales" not in scot
    ni = research.tools_block("education", ["northern-ireland"])
    assert "www.education-ni.gov.uk" in ni and "www.gov.scot" not in ni
    uk = research.tools_block("health", ["uk"])
    assert "www.ons.gov.uk" in uk and "www.gov.scot" not in uk


def _server(pages):
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = pages.get(self.path.split("?")[0])
            if body is None:
                self.send_response(404); self.end_headers(); return
            self.send_response(200); self.send_header("Content-Type", "text/html"); self.end_headers()
            self.wfile.write(body.encode())
        def log_message(self, *a): pass
    srv = http.server.HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"127.0.0.1:{srv.server_address[1]}"


@pytest.fixture
def noproxy(monkeypatch):
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.delenv(k, raising=False)


def test_robots_disallowing_claude_is_respected(env, monkeypatch, noproxy):
    from bbw import research
    srv, host = _server({"/robots.txt": "User-agent: ClaudeBot\nDisallow: /\n", "/doc": "<p>hi</p>"})
    monkeypatch.setattr(research, "ALLOWED_HOSTS", {host})
    with pytest.raises(research.NotAllowed, match="robots"):
        research._get(f"http://{host}/doc")
    srv.shutdown()


def test_site_search_fetches_results_on_same_host(env, monkeypatch, noproxy):
    from bbw import research
    doc = "<html><body><article><h1>Waiting times statistics</h1>" + "<p>Median wait was 12 weeks in 2026 across all boards in the period.</p>" * 5 + "</article></body></html>"
    srv, host = _server({"/search/": '<a href="/publications/waits-2026/">r</a><a href="https://evil.example/publications/x/">x</a><a href="/about/">a</a>',
                         "/publications/waits-2026/": doc})
    monkeypatch.setattr(research, "ALLOWED_HOSTS", {host})
    src = {"id": "t", "search": {"url": f"http://{host}/search/?q={{q}}", "result": "/publications/[a-z0-9-]+/?"}}
    docs = research.site_search(src, "waiting times")
    assert [d["url"] for d in docs] == [f"http://{host}/publications/waits-2026/"]
    srv.shutdown()


def test_evidence_redirect_rechecks_robots(env, monkeypatch, noproxy):
    from bbw import research
    srv_b, host_b = _server({"/robots.txt": "User-agent: *\nDisallow: /private/\n", "/private/doc": "<p>no</p>"})

    class R(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/robots.txt":
                self.send_response(404); self.end_headers(); return
            self.send_response(302); self.send_header("Location", f"http://{host_b}/private/doc"); self.end_headers()
        def log_message(self, *a): pass
    srv_a = http.server.HTTPServer(("127.0.0.1", 0), R)
    threading.Thread(target=srv_a.serve_forever, daemon=True).start()
    host_a = f"127.0.0.1:{srv_a.server_address[1]}"
    monkeypatch.setattr(research, "ALLOWED_HOSTS", {host_a, host_b})     # both hosts allowlisted
    with pytest.raises(research.NotAllowed, match="redirect target"):
        research._get(f"http://{host_a}/go")
    srv_a.shutdown(); srv_b.shutdown()


def test_user_requested_policy_reaches_evidence(env, monkeypatch, noproxy):
    monkeypatch.delenv("BBW_ALSO_RESPECT", raising=False)
    from bbw import ingest, research
    srv, host = _server({"/robots.txt": "User-agent: ClaudeBot\nDisallow: /\n", "/doc": "<p>hi</p>"})
    monkeypatch.setattr(research, "ALLOWED_HOSTS", {host})
    assert not research.robots_ok(f"http://{host}/doc")       # autonomous: ClaudeBot rule applies
    ingest.user_requested()
    assert research.robots_ok(f"http://{host}/doc")           # requested run: same rule as the BBC path
    srv.shutdown()


def test_sentence_refs_normalised():
    from bbw import gates
    assert [gates.sentence_ref(r) for r in (3, "3", "S3", "s 3", "[s3]", "sentence 3", "Headline", "sf", "x9")] == \
        ["s3", "s3", "s3", "s3", "s3", "s3", "h", "sf", "x9"]
    assert gates.as_int("#2") == 2 and gates.as_int(None) is None
    assert gates.as_bool("true") is True and gates.as_bool("No") is False and gates.as_bool(None) is None


def test_writer_sources_and_assessments_normalised():
    from bbw import gates
    assert gates.source_ids("C1, e2") == ["c1", "e2"] and gates.source_ids(["[c3]", "c3"]) == ["c3"]
    assert gates.source_ids(None) == []
    assert gates.assessment_kind("Attribution") == "attribution"
    assert gates.assessment_kind("headline|evidence|attribution") == "headline|evidence|attribution"
    assert gates.assessment_kind("vibes") == "vibes"
