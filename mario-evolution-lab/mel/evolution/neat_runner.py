"""Headless, seeded, checkpointed NEAT training.

The NEAT algorithm itself is neat-python 0.92, unchanged. This module adds:
* evaluation in worker processes (one emulator each; results do not depend
  on the worker count, because every episode's seed is derived from the run
  seed, generation, genome and episode, never from scheduling);
* fault isolation (an exception or a crashed worker gives that genome the
  configured failure fitness and a line in failures.jsonl);
* per-generation metrics, champions and checkpoints in a run directory.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
import multiprocessing as mp

import neat
import numpy as np

from ..agents.neat_agent import NeatAgent, load_neat_config
from ..environments.mario import EnvConfig, make_env
from ..evaluation.episode import run_episode
import gzip
import json

from ..environments.observations import ObservationEncoder
from ..storage.experiments import RunDir, file_sha256, write_json
from .budget import Budget, StopTraining, ThermalLog, read_cpu_temp


def episode_seed(run_seed: int, generation: int, state: str, episode: int) -> int:
    """Start seed for an episode. It does not depend on the genome, so every
    genome in a generation faces exactly the same starts (paired selection)."""
    text = f"{run_seed}:{generation}:{state}:{episode}".encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:4], "little") & 0x7FFFFFFF


def generation_states(t: dict, generation: int) -> list[str]:
    """The training levels used in ``generation``: all of them, or a seeded
    subset of ``states_per_generation`` (the same for every genome)."""
    states = list(t["states"])
    k = t.get("states_per_generation")
    if not k or k >= len(states):
        return states
    return sorted(random.Random(f"{t['seed']}:{generation}:levels").sample(states, k), key=states.index)


# -- worker side -----------------------------------------------------------------
_WORKER: dict = {}


def _init_worker(spec: dict) -> None:
    _WORKER.clear()
    _WORKER["spec"] = spec
    _WORKER["config"] = load_neat_config(spec["neat_config_path"])
    _WORKER["envs"] = {}


def _env(state: str):
    envs = _WORKER["envs"]
    if state not in envs:
        cfg = dict(_WORKER["spec"]["env"], state=state)
        envs[state] = make_env(EnvConfig.from_dict(cfg))
    return envs[state]


def evaluate_genome(genome, generation: int) -> dict:
    spec = _WORKER["spec"]
    t = spec["training"]
    agent = NeatAgent(genome, _WORKER["config"], spec["network"])
    episodes = []
    stop_c = t["thermal"].get("stop_c")

    max_s = t["budget"].get("max_episode_seconds")
    started = [0.0]

    def too_hot():
        # Hard limits inside an episode: CPU temperature and wall-clock time
        # (the frame cap is env.max_frames).
        if max_s is not None and time.perf_counter() - started[0] > max_s:
            return f"episode over {max_s}s wall clock"
        if stop_c is None:
            return None
        temp = read_cpu_temp()
        return f"cpu {temp:.0f}C >= hard limit {stop_c}C" if temp is not None and temp >= stop_c else None

    for state in generation_states(t, generation):
        for ep in range(t["episodes_per_state"]):
            seed = episode_seed(t["seed"], generation, state, ep)
            try:
                env = _env(state)
            except Exception as exc:  # noqa: BLE001
                episodes.append({"state": state, "seed": seed, "fitness": float("nan"),
                                 "error": f"environment: {exc!r}", "components": {}, "behaviour": {}})
                continue
            started[0] = time.perf_counter()
            r = run_episode(agent, env, spec["fitness"]["name"], spec["fitness"].get("params"), seed=seed,
                            keep_actions=True, abort_check=too_hot)
            episodes.append(r.to_dict(with_trace=True))
    errors = [e["error"] for e in episodes if e.get("error")]
    if errors:
        fitness = float(t["failure_fitness"])
    else:
        values = [e["fitness"] for e in episodes]
        fitness = float(np.mean(values) if t["aggregate"] == "mean" else np.min(values))
    return {"key": genome.key, "fitness": fitness, "episodes": episodes, "errors": errors}


def validate_genome(genome, states: list, seeds: list) -> dict:
    """Play the validation levels with fixed seeds. Used only to pick the
    generalist champion; the result never touches the genome's fitness."""
    spec = _WORKER["spec"]
    ev = spec["evaluation"]
    fit = ev.get("fitness") or spec["fitness"]
    agent = NeatAgent(genome, _WORKER["config"], spec["network"])
    episodes = []
    for state in states:
        for seed in seeds:
            try:
                env = _env(state)
            except Exception as exc:  # noqa: BLE001
                episodes.append({"state": state, "seed": seed, "error": f"environment: {exc!r}"})
                continue
            r = run_episode(agent, env, fit["name"], fit.get("params"), seed=int(seed))
            d = r.to_dict()
            episodes.append({k: d.get(k) for k in ("state", "seed", "fitness", "error")}
                            | {"progress": d.get("components", {}).get("progress"),
                               "completed": d.get("components", {}).get("completed", False)})
    ok = [e for e in episodes if not e.get("error")]
    return {"key": genome.key, "episodes": episodes,
            "mean_fitness": float(np.mean([e["fitness"] for e in ok])) if ok else None,
            "mean_progress": float(np.mean([e["progress"] or 0 for e in ok])) if ok else None,
            "completions": sum(1 for e in ok if e["completed"]), "errors": len(episodes) - len(ok)}


# -- main side --------------------------------------------------------------------
class PopulationEvaluator:
    """neat-python fitness function: evaluates a generation, serially or in a pool."""

    def __init__(self, spec: dict, workers: int):
        self.spec = spec
        self.workers = max(1, int(workers))
        self.generation = 0
        self.details: dict[int, dict] = {}
        self.pool = None
        self.budget = None  # set by train(); its guard runs before every genome
        if self.workers == 1:
            _init_worker(spec)

    def _cool_down(self):
        if self.budget is not None:
            self.budget.before_generation()

    def _over_time(self, t0) -> bool:
        cap = self.spec["training"]["budget"].get("max_generation_minutes")
        return cap is not None and (time.perf_counter() - t0) / 60 >= cap

    def _aborted(self, key, why):
        return {"key": key, "fitness": float(self.spec["training"]["failure_fitness"]),
                "episodes": [], "errors": [f"aborted: {why}"]}

    def __getstate__(self):
        # neat-python pickles the reporters (and so this object) into every
        # checkpoint; the process pool cannot and should not go with it.
        state = dict(self.__dict__)
        state["pool"] = None
        state["details"] = {}
        return state

    def _new_pool(self):
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)
        self.pool = ProcessPoolExecutor(
            max_workers=self.workers, mp_context=mp.get_context("spawn"),
            initializer=_init_worker, initargs=(self.spec,),
        )

    def validate(self, genomes: list) -> list[dict]:
        """Validation episodes for a few genomes (pool or in-process)."""
        ev = self.spec["evaluation"]
        states, seeds = list(ev.get("validation_states") or []), list(ev.get("validation_seeds") or [])
        if not states or not seeds:
            return []
        out = []
        for g in genomes:
            self._cool_down()
            if self.workers == 1:
                out.append(validate_genome(g, states, seeds))
            else:
                if self.pool is None:
                    self._new_pool()
                try:
                    out.append(self.pool.submit(validate_genome, g, states, seeds).result())
                except Exception as exc:  # noqa: BLE001
                    out.append({"key": g.key, "episodes": [], "mean_fitness": None, "mean_progress": None,
                                "completions": 0, "errors": 1, "error": repr(exc)})
        return out

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None

    def __call__(self, genomes, config):
        t0 = time.perf_counter()
        paused0 = self.budget.paused_s if self.budget is not None else 0.0
        results: dict[int, dict] = {}
        if self.workers == 1:
            for _key, g in genomes:
                if self._over_time(t0):
                    results[g.key] = self._aborted(g.key, "generation time cap")
                    continue
                self._cool_down()
                results[g.key] = evaluate_genome(g, self.generation)
        else:
            pending = dict(genomes)
            for attempt in range(2):
                if not pending:
                    break
                if self.pool is None or attempt > 0:
                    self._new_pool()
                # At most `workers` genomes in flight; the temperature guard
                # runs before each new one, so a hot CPU idles mid-generation.
                queue = list(pending.items())
                running: dict = {}
                broken = False
                while (queue or running) and not broken:
                    while queue and len(running) < self.workers:
                        if self._over_time(t0):
                            for k, _g in queue:
                                results[k] = self._aborted(k, "generation time cap")
                                pending.pop(k)
                            queue = []
                            break
                        self._cool_down()
                        k, g = queue.pop(0)
                        running[self.pool.submit(evaluate_genome, g, self.generation)] = k
                    if not running:
                        break
                    done, _ = wait(list(running), return_when=FIRST_COMPLETED)
                    for f in done:
                        k = running.pop(f)
                        try:
                            results[k] = f.result()
                            pending.pop(k)
                        except BrokenProcessPool:
                            broken = True  # retried once in a fresh pool, then given up
                        except Exception as exc:  # noqa: BLE001
                            results[k] = {"key": k, "fitness": float(self.spec["training"]["failure_fitness"]),
                                          "episodes": [], "errors": [f"worker: {exc!r}"]}
                            pending.pop(k)
            for k in pending:
                results[k] = {"key": k, "fitness": float(self.spec["training"]["failure_fitness"]),
                              "episodes": [], "errors": ["worker process crashed twice"]}
        for _key, g in genomes:
            r = results[g.key]
            f = r["fitness"]
            g.fitness = float(self.spec["training"]["failure_fitness"]) if (f is None or math.isnan(f)) else f
        self.details = results
        paused = (self.budget.paused_s if self.budget is not None else 0.0) - paused0
        self.paused_seconds = paused
        self.seconds = max(1e-9, time.perf_counter() - t0 - paused)


def behaviour_diversity(details: dict) -> float | None:
    """Mean pairwise L1 distance between genomes' behaviour descriptors
    (button rates and progress / 1000), averaged over their episodes."""
    keys = ("jump_rate", "spin_rate", "run_rate", "right_rate", "left_rate", "idle_rate")
    vecs = []
    for d in details.values():
        bs = [e.get("behaviour") for e in d["episodes"] if e.get("behaviour")]
        if bs:
            vecs.append([np.mean([b[k] for b in bs]) for k in keys] + [np.mean([b["progress"] for b in bs]) / 1000.0])
    if len(vecs) < 2:
        return None
    v = np.array(vecs)
    dist = np.abs(v[:, None, :] - v[None, :, :]).sum(axis=2)
    n = len(v)
    return float(dist.sum() / (n * (n - 1)))


class LabReporter(neat.reporting.BaseReporter):
    """Writes everything a generation produced: metrics, every episode with
    its button trace (episodes/gen-NNNNN.jsonl.gz), lineage, champions."""

    def __init__(self, run: RunDir, evaluator: PopulationEvaluator, budget: Budget | None = None,
                 reproduction=None, quiet: bool = False):
        self.run = run
        self.evaluator = evaluator
        self.budget = budget
        self.reproduction = reproduction
        self.quiet = quiet
        self.best_ever = -math.inf
        self.best_validation = -math.inf
        (run.path / "episodes").mkdir(exist_ok=True)

    def start_generation(self, generation):
        self.evaluator.generation = generation

    def _write_episodes(self, generation, population, species):
        ev = self.evaluator
        ancestors = getattr(self.reproduction, "ancestors", {}) or {}
        path = self.run.path / "episodes" / f"gen-{generation:05d}.jsonl.gz"
        with gzip.open(path, "wt") as fh:
            for key, d in sorted(ev.details.items()):
                parents = list(ancestors.get(key, ()))
                try:
                    sid = species.get_species_id(key)
                except Exception:  # noqa: BLE001
                    sid = None
                fh.write(json.dumps({"generation": generation, "key": key, "fitness": population[key].fitness,
                                     "parents": parents, "species": sid, "errors": d["errors"],
                                     "episodes": d["episodes"]}, default=str) + "\n")
                self.run.append("lineage.jsonl", {"key": key, "generation": generation, "parents": parents,
                                                  "species": sid, "fitness": population[key].fitness})

    def post_evaluate(self, config, population, species, best_genome):
        ev = self.evaluator
        fits = np.array([g.fitness for g in population.values()], dtype=float)
        best = ev.details.get(best_genome.key, {})
        frames = sum(e.get("frames", 0) for d in ev.details.values() for e in d["episodes"])
        failures = [d for d in ev.details.values() if d["errors"]]
        for d in failures:
            self.run.append("failures.jsonl", {"generation": ev.generation, "key": d["key"], "errors": d["errors"]})
        comps = [e.get("components", {}) for d in ev.details.values() for e in d["episodes"]]
        record = {
            "generation": ev.generation,
            "best_fitness": float(best_genome.fitness),
            "mean_fitness": float(fits.mean()),
            "std_fitness": float(fits.std()),
            "median_fitness": float(np.median(fits)),
            "species": len(species.species),
            "population": len(population),
            "best_key": best_genome.key,
            "best_nodes": len(best_genome.nodes),
            "best_connections": sum(1 for c in best_genome.connections.values() if c.enabled),
            "best_episodes": [{k: e.get(k) for k in ("state", "seed", "fitness", "components", "behaviour", "stop_reason", "action_hash")} for e in best.get("episodes", [])],
            "completion_rate": float(np.mean([c.get("completed", False) for c in comps])) if comps else 0.0,
            "max_progress": max((c.get("progress", 0) for c in comps), default=0),
            "failures": len(failures),
            "aborted": sum(1 for d in failures if any(str(e).startswith("aborted") for e in d["errors"])
                           or any(str(x.get("error", "")).startswith("aborted") for x in d["episodes"])),
            "levels": generation_states(ev.spec["training"], ev.generation),
            "frames": frames,
            "eval_seconds": round(ev.seconds, 3),
            "frames_per_second": round(frames / ev.seconds, 1) if ev.seconds else None,
            "behaviour_diversity": behaviour_diversity(ev.details),
            "stop_reasons": _count(e.get("stop_reason") for d in ev.details.values() for e in d["episodes"]),
            "cpu_temp_c": self.budget.temperature() if self.budget is not None else None,
            "thermal_pause_seconds": round(getattr(ev, "paused_seconds", 0.0), 1),
        }
        self.run.append("metrics.jsonl", record)
        self._write_episodes(ev.generation, population, species)
        if best_genome.fitness > self.best_ever:
            self.best_ever = best_genome.fitness
            NeatAgent(best_genome, config, ev.spec["network"]).save(
                self.run.path / "champions" / f"gen{ev.generation:05d}-key{best_genome.key}.pkl.gz")
        if not self.quiet:
            print(f"gen {ev.generation:4d}  best {record['best_fitness']:9.1f}  mean {record['mean_fitness']:9.1f}  "
                  f"species {record['species']:2d}  progress {record['max_progress']:5d}  "
                  f"done {record['completion_rate']:.2f}  fails {record['failures']}  "
                  f"{record['frames_per_second']} fps  {record['eval_seconds']:.1f}s  "
                  f"cpu {record['cpu_temp_c']}C", flush=True)
        self._validate(config, population)
        if self.budget is not None:
            self.budget.after_generation(ev.generation, frames, float(best_genome.fitness))

    def _validate(self, config, population):
        """Generalist champion: the top training genomes play the validation
        levels; the best by mean validation fitness is saved as
        champions/generalist.pkl.gz. Training fitness is not changed."""
        ev = self.evaluator
        t = ev.spec["training"]
        every, top = int(t.get("validate_every") or 0), int(t.get("validate_top") or 0)
        if every <= 0 or top <= 0 or ev.generation % every != every - 1:
            return
        ranked = sorted(population.values(), key=lambda g: g.fitness if g.fitness is not None else -math.inf,
                        reverse=True)[:top]
        t0 = time.perf_counter()
        results = ev.validate(ranked)
        if not results:
            return
        new_best = None
        for g, r in zip(ranked, results):
            r.update(generation=ev.generation, training_fitness=g.fitness)
            self.run.append("validation.jsonl", r)
            if r["mean_fitness"] is not None and r["mean_fitness"] > self.best_validation:
                self.best_validation, new_best = r["mean_fitness"], (g, r)
        if new_best is not None:
            g, r = new_best
            agent = NeatAgent(g, config, ev.spec["network"])
            agent.save(self.run.path / "champions" / "generalist.pkl.gz")
            write_json(self.run.path / "champions" / "generalist.json",
                       {k: r[k] for k in ("key", "generation", "training_fitness", "mean_fitness",
                                          "mean_progress", "completions")})
        if not self.quiet:
            best = max((r["mean_fitness"] for r in results if r["mean_fitness"] is not None), default=None)
            print(f"  validation: top {len(results)} -> best {best} (ever {self.best_validation:.1f})  "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)


def _count(items) -> dict:
    out: dict = {}
    for i in items:
        i = str(i or "error")
        out[i] = out.get(i, 0) + 1
    return out


def _lines(path, needle: str) -> int:
    try:
        return sum(1 for line in open(path) if needle in line)
    except OSError:
        return 0


def _read_json(path):
    try:
        return json.loads(open(path).read())
    except OSError:
        return None


def train(cfg: dict, run_root, generations: int | None = None, resume: str | None = None,
          workers: int | None = None, quiet: bool = False) -> dict:
    t = cfg["training"]
    gens = int(generations if generations is not None else t["generations"])
    workers = int(workers if workers is not None else t["workers"])
    run = RunDir.create(run_root, cfg["name"])
    extra = {"neat_config_sha256": file_sha256(cfg["neat_config_path"]),
             "neat_config_text": open(cfg["neat_config_path"]).read(), "resume": resume,
             "generations_requested": gens, "workers": workers}
    run.write_manifest(cfg, extra, backend=cfg["env"]["backend"])

    neat_cfg = load_neat_config(cfg["neat_config_path"])
    obs = ObservationEncoder(cfg["env"]["observation"], downscale=cfg["env"]["downscale"],
                             radius=cfg["env"]["grid_radius"])
    if neat_cfg.genome_config.num_inputs != obs.size:
        raise ValueError(f"{cfg['neat_config']} expects {neat_cfg.genome_config.num_inputs} inputs but the "
                         f"'{cfg['env']['observation']}' observation has {obs.size}")
    if resume:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            pop = neat.Checkpointer.restore_checkpoint(resume)  # restores the RNG state too
    else:
        random.seed(int(t["seed"]))
        pop = neat.Population(neat_cfg)
    evaluator = PopulationEvaluator(cfg, workers)
    budget = Budget(t["budget"], t["thermal"])
    evaluator.budget = budget
    reporter = LabReporter(run, evaluator, budget=budget, reproduction=pop.reproduction, quiet=quiet)
    pop.add_reporter(reporter)
    pop.add_reporter(neat.Checkpointer(int(t["checkpoint_every"]), time_interval_seconds=None,
                                       filename_prefix=str(run.path / "checkpoints" / "neat-checkpoint-")))
    started = time.time()
    status = "completed"
    thermal_log = ThermalLog(run.path / "thermal.jsonl", float(t["thermal"].get("log_seconds", 5))).start()
    try:
        pop.run(evaluator, gens)
    except neat.CompleteExtinctionException:
        status = "extinct"
    except KeyboardInterrupt:
        status = "interrupted"
    except StopTraining as stop:
        status = f"stopped: {stop.reason}"
    finally:
        evaluator.close()
        thermal = thermal_log.stop()
    # Always leave a final checkpoint so a run can be resumed or inspected.
    neat.Checkpointer(1, None, str(run.path / "checkpoints" / "neat-checkpoint-")).save_checkpoint(
        pop.config, pop.population, pop.species, pop.generation)
    summary = {"status": status, "generations_run": pop.generation, "seconds": round(time.time() - started, 1),
               "best_fitness": None if pop.best_genome is None else float(pop.best_genome.fitness),
               "best_key": None if pop.best_genome is None else pop.best_genome.key,
               "budget": budget.usage(), "thermal_log": thermal,
               "aborted_genomes": _lines(run.path / "failures.jsonl", "aborted"),
               "generalist": _read_json(run.path / "champions" / "generalist.json")}
    if pop.best_genome is not None:
        NeatAgent(pop.best_genome, pop.config, cfg["network"]).save(run.path / "champions" / "best.pkl.gz")
    write_json(run.path / "summary.json", summary)
    summary["run_dir"] = str(run.path)
    return summary
