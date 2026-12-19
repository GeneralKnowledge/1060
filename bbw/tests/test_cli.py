"""The command line: each command reaches its code (regression: a local import once shadowed ingest)."""


def test_scout_requested_runs(env, monkeypatch):
    from bbw import __main__ as cli
    calls = []
    monkeypatch.setattr(cli.ingest, "user_requested", lambda: calls.append("requested"))
    monkeypatch.setattr(cli.newsroom, "scout", lambda conn, fetch=True: calls.append(("scout", fetch)) or 0)
    cli.main(["scout", "--requested", "--no-fetch"])
    assert calls == ["requested", ("scout", False)]


def test_analyse_named_stories_only(env, monkeypatch):
    from bbw import __main__ as cli
    seen = {}
    monkeypatch.setattr(cli.newsroom, "analyse", lambda conn, limit=5, ids=None: seen.update(limit=limit, ids=ids) or [])
    cli.main(["analyse", "--stories", "a1,b2"])
    assert seen["ids"] == ["a1", "b2"]
