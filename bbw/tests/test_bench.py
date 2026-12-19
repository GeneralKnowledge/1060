"""The benchmark runner and scorer, on the fictional example case with scripted answers."""
import json, subprocess, sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent.parent / "bench"


def test_runner_refuses_without_approval(capsys):
    sys.path.insert(0, str(BENCH))
    import run_bench
    assert run_bench.main(["--include-examples"]) == 0
    assert "Not running" in capsys.readouterr().out


def test_run_and_score_example(tmp_path):
    out = tmp_path / "res"
    r = subprocess.run([sys.executable, str(BENCH / "run_bench.py"), "--include-examples", "--cases", "example-fictional",
                        "--config", "script=file", "--approved-by", "test", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    res = json.loads((out / "script" / "example-fictional.json").read_text())
    assert res["final_state"] == "uncertain"
    sys.path.insert(0, str(BENCH))
    import score
    s = score.main(out)["script"]["example-fictional"]
    assert s["claim_recall"] == (3, 3)
    assert s["verdict_accuracy"] == (2, 2)
    assert s["false_accusations"] == 0          # the 'claimed' finding on s3 was overturned by the Skeptic
    assert s["skeptic_good_overturns"] == 1
    assert s["status_ok"]
    assert (out / "SUMMARY.md").exists() and (out / "rating_sheet.csv").exists()
