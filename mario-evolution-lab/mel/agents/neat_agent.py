"""NEAT genome as an Agent (recurrent network, as in the original)."""

from __future__ import annotations

import gzip
import pickle
import warnings
from pathlib import Path

import neat

from .base import Agent


def load_neat_config(path) -> neat.Config:
    """Load a neat-python config. 0.92 warns about defaulted keys the 2020
    config never set (e.g. no_fitness_termination); the defaults are what the
    original run used, so the warnings are silenced here, not hidden in runs:
    the manifest stores the full parsed config."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        return neat.Config(
            neat.DefaultGenome,
            neat.DefaultReproduction,
            neat.DefaultSpeciesSet,
            neat.DefaultStagnation,
            str(path),
        )


class NeatAgent(Agent):
    kind = "neat"

    def __init__(self, genome, config: neat.Config, network: str = "recurrent"):
        self.genome = genome
        self.config = config
        self.network = network
        self.reset()

    def reset(self) -> None:
        if self.network == "recurrent":
            self.net = neat.nn.RecurrentNetwork.create(self.genome, self.config)
        else:
            self.net = neat.nn.FeedForwardNetwork.create(self.genome, self.config)

    def act(self, observation) -> list[float]:
        return self.net.activate(observation.tolist() if hasattr(observation, "tolist") else observation)

    def save(self, path) -> None:
        with gzip.open(path, "wb") as fh:
            pickle.dump({"genome": self.genome, "config": self.config, "network": self.network}, fh)

    @classmethod
    def load(cls, path) -> "NeatAgent":
        with gzip.open(path, "rb") as fh:
            data = pickle.load(fh)
        return cls(data["genome"], data["config"], data.get("network", "recurrent"))

    def describe(self) -> dict:
        enabled = sum(1 for c in self.genome.connections.values() if c.enabled)
        return {
            "kind": self.kind,
            "genome_key": self.genome.key,
            "nodes": len(self.genome.nodes),
            "connections_enabled": enabled,
            "network": self.network,
        }


def genomes_from_checkpoint(path):
    """Every genome in a neat-python checkpoint, with the checkpoint's config."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        pop = neat.Checkpointer.restore_checkpoint(str(path))
    return pop.generation, pop.config, list(pop.population.values())
