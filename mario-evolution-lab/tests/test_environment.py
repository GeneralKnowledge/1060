import cv2
import numpy as np
import pytest

from mel.environments.actions import (BUTTON_INDEX, NUM_BUTTONS, SNES_BUTTONS, ActionContractError,
                                      ActionDecoder)
from mel.environments.mario import EnvConfig, make_env
from mel.environments.observations import ObservationContractError, PixelEncoder


def synth(**kw):
    return make_env(EnvConfig(backend="synthetic", state="level-0", **kw))


def test_button_order_matches_stable_retro_snes_core():
    assert SNES_BUTTONS == ("B", "Y", "SELECT", "START", "UP", "DOWN", "LEFT", "RIGHT", "A", "X", "L", "R")


def test_reset_and_step_contract():
    env = synth()
    obs, info = env.reset(seed=1)
    assert obs.shape == (1554,) and obs.dtype == np.float64
    assert 0.0 <= obs.min() and obs.max() <= 1.0
    for key in ("frame", "x", "y", "lives", "score", "coins", "dead", "level_complete"):
        assert key in info
    out = env.step([0.0] * 12)
    assert len(out) == 5
    obs2, reward, terminated, truncated, info2 = out
    assert obs2.shape == obs.shape and isinstance(reward, float)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert info2["buttons"].shape == (NUM_BUTTONS,)


def test_reset_is_repeatable():
    env = synth()
    a, _ = env.reset(seed=5)
    for _ in range(50):
        env.step_mask(np.eye(12, dtype=np.uint8)[BUTTON_INDEX["RIGHT"]])
    b, _ = env.reset(seed=5)
    assert np.array_equal(a, b)


def test_seeded_noops():
    env = synth(noop_max=30)
    n = [env.reset(seed=s)[1]["noops"] for s in range(10)]
    assert n == [env.reset(seed=s)[1]["noops"] for s in range(10)]
    assert len(set(n)) > 1 and all(0 <= x <= 30 for x in n)


def test_life_mode_ends_at_death_and_truncation_at_max_frames():
    from mel.environments.synthetic import SyntheticGame

    seed = next(s for s in range(100)
                if SyntheticGame(s).gaps and (not SyntheticGame(s).walls
                                              or SyntheticGame(s).gaps[0][0] < SyntheticGame(s).walls[0][0]))
    env = make_env(EnvConfig(backend="synthetic", state=f"level-{seed}", max_frames=5000))
    env.reset()
    right = np.zeros(12, np.uint8)
    right[BUTTON_INDEX["RIGHT"]] = 1
    for _ in range(5000):
        _, _, term, trunc, info = env.step_mask(right)
        if term or trunc:
            break
    assert term and info["dead"]  # walking right without jumping falls into the first pit
    env = synth(max_frames=10)
    env.reset()
    for i in range(10):
        _, _, term, trunc, _ = env.step_mask(np.zeros(12, np.uint8))
    assert trunc and not term


def test_threshold_decoder():
    d = ActionDecoder("threshold")
    out = [0.0] * 12
    out[BUTTON_INDEX["RIGHT"]] = 0.7
    out[BUTTON_INDEX["B"]] = 0.5
    out[BUTTON_INDEX["A"]] = 0.49
    out[BUTTON_INDEX["START"]] = 0.9
    m = d.decode(out)
    assert m[BUTTON_INDEX["RIGHT"]] == 1 and m[BUTTON_INDEX["B"]] == 1
    assert m[BUTTON_INDEX["A"]] == 0 and m[BUTTON_INDEX["START"]] == 0  # START masked


def test_legacy_decoder_matches_retro_int_truncation():
    d = ActionDecoder("legacy_truncate")
    out = [0.999999, 1.0, 0.0, 0.0, 1e-30, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    m = d.decode(out)
    # retro: action |= int(ap[i]) << i, then bit i is the button
    action = 0
    for i, v in enumerate(out):
        action |= int(v) << i
    expected = [(action >> i) & 1 for i in range(12)]
    assert list(m) == expected
    assert m[BUTTON_INDEX["Y"]] == 1 and m[BUTTON_INDEX["B"]] == 0


@pytest.mark.parametrize("bad", [[0.0] * 11, [0.0] * 13, [float("nan")] + [0.0] * 11])
def test_decoder_rejects_bad_outputs(bad):
    with pytest.raises(ActionContractError):
        ActionDecoder("threshold").decode(bad)


def test_legacy_decoder_rejects_out_of_range():
    with pytest.raises(ActionContractError):
        ActionDecoder("legacy_truncate").decode([2.0] + [0.0] * 11)


def _original_preprocessing(rgb):
    """Copied from marioworld.py (eval_genomes), minus the GUI calls."""
    inx, iny, inc = rgb.shape
    inx = int(inx / 6)
    iny = int(iny / 6)
    scaledimg = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
    scaledimg = cv2.resize(scaledimg, (inx, iny))
    ob = cv2.cvtColor(scaledimg, cv2.COLOR_RGB2GRAY)
    return np.ndarray.flatten(ob)


def test_legacy_pixels_reproduce_marioworld_exactly():
    rgb = np.random.default_rng(0).integers(0, 256, (224, 256, 3), dtype=np.uint8)
    ours = PixelEncoder("legacy_pixels").encode(rgb)
    theirs = _original_preprocessing(rgb)
    assert ours.shape == (1554,) and np.array_equal(ours, theirs.astype(np.float64))


def test_modern_pixels_differ_only_in_handling():
    rgb = np.zeros((224, 256, 3), np.uint8)
    rgb[..., 0] = 255  # pure red: legacy treats it as blue
    legacy = PixelEncoder("legacy_pixels").encode(rgb)
    modern = PixelEncoder("modern_pixels").encode(rgb)
    assert legacy.size == modern.size == 1554
    assert abs(modern[0] - 76 / 255) < 0.01  # 0.299 * 255
    assert abs(legacy[0] - 29) <= 1  # 0.114 * 255


def test_encoder_rejects_wrong_frames():
    with pytest.raises(ObservationContractError):
        PixelEncoder().encode(np.zeros((240, 256, 3), np.uint8))
    with pytest.raises(ObservationContractError):
        PixelEncoder().encode(np.zeros((224, 256, 3), np.float32))


def test_unknown_env_settings_are_rejected():
    with pytest.raises(ValueError):
        EnvConfig.from_dict({"backend": "synthetic", "framesskip": 2})
