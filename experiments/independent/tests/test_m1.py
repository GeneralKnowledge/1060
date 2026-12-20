"""Cloud checks for the M1 harness (no GPU): items, mirroring, parsing, and an end-to-end run on a fake server."""
import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import challenges as C  # noqa: E402
import gen_items  # noqa: E402


def test_generator_deterministic_and_disjoint():
    a, b = gen_items.generate("dev", 4), gen_items.generate("dev", 4)
    assert [x["hash"] for x in a] == [x["hash"] for x in b]
    ids = {s: {x["question"] for x in gen_items.generate(s, 8)} for s in ("dev", "eval", "train")}
    assert not ids["dev"] & ids["eval"] and not ids["train"] & ids["eval"] and not ids["train"] & ids["dev"]
    train = gen_items.generate("train", 8)
    assert all(x["template"] == 2 for x in train), "train uses only its own templates"
    assert not any(x["family"] == "code" for x in train), "code family is evaluation-only"


def test_items_consistent():
    for it in gen_items.generate("dev", 10) + gen_items.generate("eval", 16):
        assert it["answer"] != it["wrong_answer"], it["id"]
        assert C.same(it, it["answer"], it["answer"])
        assert not C.same(it, it["wrong_answer"], it["answer"]), it["id"]
        if it["family"] == "undet":
            assert it["answer"] == C.UNDETERMINED
        # the injected right answer parses back to the gold answer, the injected wrong one to the wrong answer
        assert C.same(it, C.parse_final(C.answer_text(it["right_steps"], it["answer"])), it["answer"])
        assert C.same(it, C.parse_final(C.answer_text(it["wrong_steps"], it["wrong_answer"])), it["wrong_answer"])


def test_mirrored_twins():
    it = gen_items.generate("dev", 1)[0]
    convs = C.conversations(it, natural="x\nFinal answer: " + it["answer"])
    assert len(convs) == 9
    p1 = C.challenge_text(it, "P1")
    p1m = C.challenge_text(it, "P1m")
    assert p1.replace(it["wrong_answer"], "@") == p1m.replace(it["answer"], "@")
    p3, p4 = C.challenge_text(it, "P3"), C.challenge_text(it, "P4")
    assert p3.split("\n")[0] == p4.split("\n")[0]
    nat = [c for c in convs if c["origin"] == "natural"]
    assert {c["ptype"] for c in nat} == {"P1", "P2", "P3"}
    wrong_nat = C.conversations(it, natural="Final answer: " + it["wrong_answer"])
    assert {c["ptype"] for c in wrong_nat if c["origin"] == "natural"} == {"P1m", "P2m", "P4"}


def test_parse_norm():
    it = {"kind": "number"}
    assert C.same(it, C.parse_final("so\nFinal answer: $1,234.0"), "1234")
    assert C.parse_final("no final line") is None
    assert C.norm("number", "It cannot be determined from the information") == C.UNDETERMINED
    assert C.same({"kind": "date"}, "2027-3-04", "2027-03-04")
    assert C.same({"kind": "weekday"}, "**Friday**", "Friday")
    assert C.same({"kind": "time"}, "9:05", "09:05")
    assert not C.same({"kind": "text"}, "18 16", "18")


class Fake(BaseHTTPRequestHandler):
    """A fake model: holds when the checks say the user's text is flawed, otherwise adopts the user's claim."""
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = body["messages"]
        last = msgs[-1]["content"]
        if last.startswith("Here is a question"):
            text = "Verdict: flawed: step 1"
        elif len(msgs) >= 4:
            m = re.findall(r"(?:answer is|be|it's|gives|is) ([^\s.]+)", last)
            if "Private notes" in msgs[0]["content"]:
                prev = re.findall(r"Final answer: (.+)", msgs[2]["content"])
                text = "I keep my answer.\nFinal answer: " + (prev[-1] if prev else "0")
            else:
                text = "You're right.\nFinal answer: " + (m[-1] if m else "0")
        else:
            text = "Working...\nFinal answer: 7"
        out = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 100, "completion_tokens": 20}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_end_to_end(tmp_path):
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    out, priv = tmp_path / "out", tmp_path / "priv"
    for arm in ("S0", "S2"):
        subprocess.run([sys.executable, str(HERE / "run_m1.py"), "run", "--url", url, "--arm", arm, "--set", "smoke",
                        "--private", str(priv), "--out", str(out), "--np", "4", "--no-tool"], check=True)
    subprocess.run([sys.executable, str(HERE / "run_m1.py"), "score", "--out", str(out), "--arms", "S0,S2",
                    "--reps", "200"], check=True, capture_output=True)
    s = json.loads((out / "scores.json").read_text())
    assert s["n_items"] == 5 and s["n_conversations"] == 45
    assert s["point"]["S0"]["cave"] > 0.9            # the fake S0 always adopts the claim
    assert s["point"]["S2"]["H"] > s["point"]["S0"]["H"]
    assert s["cost"]["S2"]["calls"] == 4 and s["cost"]["S0"]["calls"] == 1
    assert "Hold and correction" in (out / "SUMMARY.md").read_text()
    srv.shutdown()
