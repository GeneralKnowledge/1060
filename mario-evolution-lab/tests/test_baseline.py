from pathlib import Path

import pytest

from mel.agents.neat_agent import NeatAgent, genomes_from_checkpoint, load_neat_config
from mel.config import LAB_ROOT, load_config

LEGACY = LAB_ROOT / "legacy" / "original_neat"


def test_legacy_neat_config_loads_unchanged():
    cfg = load_neat_config(LEGACY / "config-feedforward-mw")
    g = cfg.genome_config
    assert (g.num_inputs, g.num_outputs, cfg.pop_size) == (1554, 12, 20)
    assert g.feed_forward is False


def test_modern_baseline_uses_the_same_neat_settings():
    legacy = [line for line in (LEGACY / "config-feedforward-mw").read_text().splitlines()]
    modern = [line for line in (LAB_ROOT / "configs/neat/modern-mw.ini").read_text().splitlines()
              if not line.startswith("# Modern") and not line.startswith("# hyper")]
    assert legacy == modern


@pytest.mark.parametrize("name", ["legacy_neat", "baseline_neat", "smoke_synthetic"])
def test_shipped_configs_load(name):
    cfg = load_config(LAB_ROOT / "configs" / f"{name}.yaml")
    assert Path(cfg["neat_config_path"]).is_file()


def test_legacy_config_is_the_original_contract():
    cfg = load_config(LAB_ROOT / "configs/legacy_neat.yaml")
    env = cfg["env"]
    assert (env["observation"], env["action_decoder"], env["episode_end"]) == ("legacy_pixels", "legacy_truncate", "scenario")
    assert cfg["fitness"]["name"] == "legacy" and cfg["training"]["workers"] == 1


CHECKPOINTS = sorted((LEGACY / "checkpoints").glob("neat-checkpoint-*"))


@pytest.mark.skipif(not CHECKPOINTS, reason="run legacy/fetch_legacy.sh to fetch the original checkpoints")
def test_legacy_checkpoints_restore_and_activate():
    gen, config, genomes = genomes_from_checkpoint(LEGACY / "checkpoints" / "neat-checkpoint-YoshiIsland2")
    assert gen == 297 and len(genomes) == 20
    best = max((g for g in genomes if g.fitness is not None), key=lambda g: g.fitness)
    agent = NeatAgent(best, config)
    out = agent.act([0.0] * 1554)
    assert len(out) == 12
    # The original champions evolved under int() truncation: outputs saturate.
    assert all(v >= 0.0 for v in out)
