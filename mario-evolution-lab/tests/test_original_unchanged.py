"""The untouched marioworld.py and the lab's legacy reproduction must agree."""

import gzip
import hashlib
import json
import subprocess
import sys

from mel.config import LAB_ROOT, load_config
from mel.evolution.neat_runner import train
from mel.storage.experiments import RunDir

ORIGINAL = LAB_ROOT / "legacy/original_neat/marioworld.py"
ORIGINAL_BLOB = "f95f31f4004033a60c5e9ed686f9a92fa049157d"


def test_original_file_is_byte_for_byte_the_2020_version():
    # git blob SHA-1 of marioworld.py at healthpotionstudios/MarioWorldAI-NEAT@41df8eb
    data = ORIGINAL.read_bytes()
    blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
    assert blob == ORIGINAL_BLOB


def test_original_script_and_lab_legacy_mode_give_identical_fitness(tmp_path):
    out = tmp_path / "original"
    subprocess.run([sys.executable, str(LAB_ROOT / "legacy/run_original.py"), "--out", str(out),
                    "--generations", "2", "--seed", "5", "--backend", "synthetic"],
                   check=True, capture_output=True, timeout=600)
    original = [json.loads(line) for line in (out / "fitness.jsonl").read_text().splitlines()]

    cfg = load_config({
        "name": "legacy_on_synthetic", "neat_config": "legacy/original_neat/config-feedforward-mw",
        "env": {"backend": "synthetic", "state": "level-0", "observation": "legacy_pixels",
                "action_decoder": "legacy_truncate", "episode_end": "scenario", "max_frames": 1_000_000},
        "fitness": {"name": "legacy"},
        "training": {"generations": 2, "workers": 1, "seed": 5, "thermal": {"pause_c": None}},
    })
    s = train(cfg, tmp_path / "lab", quiet=True)
    lab = []
    for gen in (0, 1):
        with gzip.open(RunDir(s["run_dir"]).path / "episodes" / f"gen-{gen:05d}.jsonl.gz", "rt") as fh:
            lab.append({str(g["key"]): g["fitness"] for g in map(json.loads, fh)})
    assert [o["fitness"] for o in original] == lab
