"""The public API contract: the demo build validates against the v1 schemas."""
import json, subprocess, sys
from pathlib import Path

import jsonschema

ROOT = Path(__file__).resolve().parent.parent


def test_demo_build_matches_api_schemas(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "demo" / "build_demo.py"), str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    api, sch = tmp_path / "api", ROOT / "api" / "schema"
    load = lambda p: json.loads(p.read_text())
    for name, schema in [("stories.json", "stories"), ("articles.json", "articles"), ("investigations.json", "investigations"),
                         ("registry.json", "registry")]:
        jsonschema.validate(load(api / name), load(sch / f"{schema}.schema.json"))
    arts = list((api / "articles").glob("*.json"))
    assert len(arts) == 6
    for p in arts:
        jsonschema.validate(load(p), load(sch / "article.schema.json"))
    assert all(s["demo"] for s in load(api / "stories.json"))


def test_tokens_build_and_contrast():
    r = subprocess.run([sys.executable, str(ROOT / "design" / "build_tokens.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
