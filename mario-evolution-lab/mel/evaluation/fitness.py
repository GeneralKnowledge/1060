"""Fitness functions, each a small state machine over one episode.

    fn = make_fitness(name, **params)
    fn.start(info)                    # after reset
    stop = fn.update(reward, info)    # after every step; True ends the episode
    score = fn.result()               # FitnessResult(fitness, components)

``legacy``       marioworld.py's rule, reproduced exactly (quirks included).
``progress_v1``  the modern baseline's rule: distance, completion, time.

Both always report the same component names, so a legacy-trained and a
modern-trained agent can be compared on identical measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class FitnessResult:
    fitness: float
    components: dict = field(default_factory=dict)
    stop_reason: str = ""


class _Tracker:
    """Measurements every fitness function shares."""

    def start(self, info: dict) -> None:
        self.start_x = info["x"]
        self.max_x = info["x"]
        self.frames = 0
        self.frames_to_max = 0
        self.reward_sum = 0.0
        self.died = False
        self.completed = False
        self.score = info["score"]
        self.coins = info["coins"]

    def track(self, reward: float, info: dict) -> None:
        self.frames += 1
        self.reward_sum += reward
        if info["x"] > self.max_x:
            self.max_x = info["x"]
            self.frames_to_max = self.frames
        self.died = self.died or info["dead"]
        self.completed = self.completed or info["level_complete"]
        self.score = info["score"]
        self.coins = info["coins"]

    def components(self) -> dict:
        return {
            "progress": self.max_x - self.start_x,
            "max_x": self.max_x,
            "completed": bool(self.completed),
            "died": bool(self.died),
            "frames": self.frames,
            "frames_to_max": self.frames_to_max,
            "score": self.score,
            "coins": self.coins,
            "game_reward": self.reward_sum,
        }


class LegacyFitness(_Tracker):
    """marioworld.py, line for line:

        fitness_current += rew
        if fitness_current > current_max_fitness: reset counter else counter += 1
        if done or counter == 350 or info['lives'] == 3:
            fitness_current += info['score']; stop

    Quirks kept on purpose: progress (xMax) is tracked but never used; the
    stall counter watches the score, not movement, so a Mario walking right
    without scoring is stopped after 350 frames; ``lives == 3`` assumes the
    save state starts with 4 lives (true for every original state), i.e. the
    first death ends the episode.
    """

    name = "legacy"

    def __init__(self, stall_frames: int = 350, stop_lives: int = 3):
        self.stall_frames = stall_frames
        self.stop_lives = stop_lives

    def start(self, info: dict) -> None:
        super().start(info)
        self.fitness = 0.0
        self.best = 0.0
        self.counter = 0
        self.reason = ""

    def update(self, reward: float, info: dict, done: bool = False) -> bool:
        self.track(reward, info)
        self.fitness += reward
        if self.fitness > self.best:
            self.best = self.fitness
            self.counter = 0
        else:
            self.counter += 1
        if done or self.counter == self.stall_frames or info["lives"] == self.stop_lives:
            self.reason = "done" if done else ("stall" if self.counter == self.stall_frames else "life_lost")
            self.fitness += info["score"]
            return True
        return False

    def result(self) -> FitnessResult:
        return FitnessResult(float(self.fitness), self.components(), self.reason)


class ProgressFitness(_Tracker):
    """Modern baseline rule (``progress_v1``).

    fitness = progress in pixels
            + completion_bonus if the level was completed
            + time_bonus_per_frame * frames saved below max_frames (completion only)

    The episode stops at death, completion, or when the furthest x has not
    improved for ``stall_frames`` frames. Score and coins are reported but
    not rewarded, so collecting things near the start cannot beat progress.
    """

    name = "progress_v1"

    def __init__(self, stall_frames: int = 600, completion_bonus: float = 5000.0,
                 time_bonus_per_frame: float = 0.1, max_frames: int = 20_000):
        self.stall_frames = stall_frames
        self.completion_bonus = completion_bonus
        self.time_bonus_per_frame = time_bonus_per_frame
        self.max_frames = max_frames

    def start(self, info: dict) -> None:
        super().start(info)
        self.reason = ""

    def update(self, reward: float, info: dict, done: bool = False) -> bool:
        self.track(reward, info)
        if self.completed:
            self.reason = "completed"
        elif self.died:
            self.reason = "died"
        elif done:
            self.reason = "done"
        elif self.frames - self.frames_to_max >= self.stall_frames:
            self.reason = "stall"
        elif self.frames >= self.max_frames:
            self.reason = "max_frames"
        return bool(self.reason)

    def result(self) -> FitnessResult:
        c = self.components()
        fitness = float(c["progress"])
        if self.completed:
            fitness += self.completion_bonus
            fitness += self.time_bonus_per_frame * max(0, self.max_frames - self.frames)
        return FitnessResult(fitness, c, self.reason)


FITNESS = {"legacy": LegacyFitness, "progress_v1": ProgressFitness}


def make_fitness(name: str, **params):
    if name not in FITNESS:
        raise ValueError(f"unknown fitness {name!r}; expected one of {sorted(FITNESS)}")
    return FITNESS[name](**params)
