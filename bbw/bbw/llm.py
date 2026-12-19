"""Model backends. Every agent asks for JSON and names its role.

- openai: any OpenAI-compatible server (bonsai_serve / llama-server on the laptop).
- file:   a prompt/answer mailbox. Missing answers are written to
          runs/mailbox/pending/<key>.json and the run pauses; an analyst (the
          cloud stand-in) writes runs/mailbox/answers/<key>.json and the run
          resumes from its checkpoint. Answers record who wrote them.
"""
import json, os, re, urllib.request
from pathlib import Path

from .util import RUNS, sha256, write_json


class Pending(Exception):
    """An answer is not available yet; the run should pause and resume later."""


def _extract_json(text: str):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=0)
    return json.loads(text[start:])


class OpenAIBackend:
    def __init__(self, base_url=None, model=None, temperature=0.2, max_tokens=int(os.environ.get("BBW_MAX_TOKENS", "2048"))):
        self.base = (base_url or os.environ.get("BBW_LLM_URL", "http://127.0.0.1:8080/v1")).rstrip("/")
        self.model = model or os.environ.get("BBW_LLM_MODEL", "bonsai-9b")
        self.temperature, self.max_tokens = temperature, max_tokens
        self.name = f"openai:{self.model}"

    def ask(self, role, system, user, schema_hint=None):
        body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                "response_format": {"type": "json_object"},
                "chat_template_kwargs": {"enable_thinking": os.environ.get("BBW_THINK", "0") == "1"}}
        req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            out = json.loads(r.read())
        text = out["choices"][0]["message"]["content"]
        try:
            return _extract_json(text), {"backend": self.name}
        except Exception:
            # one repair attempt, then fail loudly (the gate records it)
            body["messages"] += [{"role": "assistant", "content": text},
                                 {"role": "user", "content": "That was not valid JSON. Reply with the JSON object only."}]
            req = urllib.request.Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=1800) as r:
                out = json.loads(r.read())
            return _extract_json(out["choices"][0]["message"]["content"]), {"backend": self.name, "repaired": True}


class FileBackend:
    def __init__(self, root=None):
        self.root = Path(root or (RUNS / "mailbox"))
        self.name = "file"

    def ask(self, role, system, user, schema_hint=None):
        key = f"{role}-{sha256(system + '\n' + user)[:16]}"
        ans = self.root / "answers" / f"{key}.json"
        if ans.exists():
            a = json.loads(ans.read_text())
            return a["answer"], {"backend": f"file:{a.get('analyst', 'unknown')}"}
        write_json(self.root / "pending" / f"{key}.json",
                   {"role": role, "system": system, "user": user})
        raise Pending(key)


def get_backend():
    kind = os.environ.get("BBW_BACKEND", "file")
    return OpenAIBackend() if kind == "openai" else FileBackend()
