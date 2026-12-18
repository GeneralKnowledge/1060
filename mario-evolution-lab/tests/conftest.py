import pytest

from mel.config import load_config


@pytest.fixture
def smoke_cfg():
    def make(**over):
        base = {
            "name": "test",
            "neat_config": "configs/neat/smoke-synthetic.ini",
            "env": {"backend": "synthetic", "state": "level-0", "max_frames": 1500, "downscale": 16},
            "fitness": {"name": "progress_v1", "params": {"stall_frames": 100, "max_frames": 1500}},
            "training": {"generations": 2, "workers": 1, "seed": 3, "checkpoint_every": 1},
        }
        for k, v in over.items():
            if isinstance(v, dict):
                base.setdefault(k, {}).update(v)
            else:
                base[k] = v
        return load_config(base)

    return make
