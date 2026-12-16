"""Ability experiment (user, 2026-12-13): do pre-generated abilities make Bonsai better than primitive tools?

10 tasks (ability_tasks.py: 5 primitive, 3 composed, 2 needing generated code) x 2 interfaces (tools | abilities), same
world, runtime, scorer and reply formats as bench.py. Outputs go to --out like bench.py, tagged <tag>-tools and
<tag>-abilities.

  python3 abilities/ability_bench.py --model oracle --out /tmp/ab           # harness self-check
  python3 abilities/ability_bench.py --url http://127.0.0.1:8391 --tag bonsai9b --modes native --out DIR"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "agent"))
import bench  # noqa: E402
import ability_tasks as tasks  # noqa: E402


def main(argv):
    ifaces = ["tools", "abilities"]
    if "--iface" in argv:
        i = argv.index("--iface")
        ifaces = argv[i + 1].split(",")
        argv = argv[:i] + argv[i + 2:]
    tag = "oracle" if "--model" in argv and argv[argv.index("--model") + 1] in ("oracle", "random") else "http"
    if "--tag" in argv:
        i = argv.index("--tag")
        tag = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    bench.CATEGORIES = tasks.CATS
    for iface in ifaces:
        bench.SCENARIOS = tasks.scenarios(iface)
        bench.main(argv + ["--tag", f"{tag}-{iface}"])


if __name__ == "__main__":
    main(sys.argv[1:])
