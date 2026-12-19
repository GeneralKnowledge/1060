import hashlib, json, os, re, time, unicodedata
from pathlib import Path

ROOT = Path(os.environ.get("BBW_HOME", Path(__file__).resolve().parent.parent))
STORE = ROOT / "store"      # private: originals and evidence (git-ignored)
RUNS = ROOT / "runs"        # analyses (git-ignored by default)


def sha256(data) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def norm(text: str) -> str:
    """Normalise for verbatim matching: unicode, quotes, dashes, whitespace."""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\u2018", "'").replace("\u2019", "'")
    t = t.replace("\u201c", '"').replace("\u201d", '"')
    t = t.replace("\u2013", "-").replace("\u2014", "-")
    return re.sub(r"\s+", " ", t).strip()


def words(text: str):
    return re.findall(r"[A-Za-z0-9£$%'.,-]+", norm(text).lower())


def read_json(p):
    return json.loads(Path(p).read_text())


def write_json(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def article_id(url: str) -> str:
    return sha256(url)[:12]
