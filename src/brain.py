"""Brython bridge connecting the JavaScript Flappy Bird loop to the Python NEAT engine."""

import os
import sys

from browser import window

# Ensure the `neat/` directory is importable in Brython and CPython.
for _candidate in ("neat", "./neat"):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from fitness import FitnessConfig, evaluate_genome
from population import Population
from utils import normalize_flappy_inputs


def _attr(obj, name, default=None):
    """Safely read an attribute or dict key from a JS/Python object."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class NeatRunner:
    """Manages the NEAT Population, prebuilt phenotypes, and per-generation stats."""

    def __init__(
        self,
        pop_size: int = 50,
        mutation_rate: float = 0.1,
        max_staleness: int = 15,
    ):
        self.fitness_config = FitnessConfig()
        self.best_score = 0
        self.best_fitness = 0.0
        self.population = None
        self.networks = []
        self.dead = []
        self.frames = []
        self.pipes_passed = []
        self.last_dist_to_gap = []
        self.hit_boundary = []
        self.reset(
            pop_size=pop_size,
            mutation_rate=mutation_rate,
            max_staleness=max_staleness,
        )

    def _rates_from_ui(self, mutation_rate: float):
        rate = max(0.01, min(0.5, float(mutation_rate)))
        return {
            "weight_mutation_rate": min(0.95, 0.65 + rate * 0.5),
            "add_connection_rate": rate,
            "add_node_rate": rate * 0.5,
        }

    def reset(
        self,
        pop_size: int = 50,
        mutation_rate: float = 0.1,
        max_staleness: int = 15,
    ):
        rates = self._rates_from_ui(mutation_rate)
        self.population = Population(
            population_size=int(pop_size),
            num_inputs=4,
            num_outputs=1,
            include_bias=True,
            max_staleness=int(max_staleness),
            weight_mutation_rate=rates["weight_mutation_rate"],
            add_connection_rate=rates["add_connection_rate"],
            add_node_rate=rates["add_node_rate"],
        )
        self.best_score = 0
        self.best_fitness = 0.0
        self._prepare_generation()

    def update_config(self, mutation_rate: float = None, max_staleness: int = None):
        if self.population is None:
            return
        if mutation_rate is not None:
            rates = self._rates_from_ui(mutation_rate)
            self.population.weight_mutation_rate = rates["weight_mutation_rate"]
            self.population.add_connection_rate = rates["add_connection_rate"]
            self.population.add_node_rate = rates["add_node_rate"]
        if max_staleness is not None:
            self.population.max_staleness = max(1, int(max_staleness))

    def _prepare_generation(self):
        count = len(self.population.genomes)
        self.networks = [
            genome.build_network(activation=self.population.activation)
            for genome in self.population.genomes
        ]
        self.dead = [False] * count
        self.frames = [0] * count
        self.pipes_passed = [0] * count
        self.last_dist_to_gap = [None] * count
        self.hit_boundary = [False] * count

    def decide(self, data, bird_index: int) -> bool:
        idx = int(bird_index)
        if idx < 0 or idx >= len(self.networks) or self.dead[idx]:
            return False

        bird_y = float(_attr(data, "birdY", 256.0))
        dist_to_pipe = float(_attr(data, "distToPipe", 225.0))
        pipe_center = float(_attr(data, "pipeCenter", 256.0))
        velocity = float(_attr(data, "velocity", 0.0))
        canvas_height = float(_attr(data, "canvasHeight", 512.0))
        canvas_width = float(_attr(data, "canvasWidth", 325.0))
        score = int(_attr(data, "score", self.pipes_passed[idx]))

        self.frames[idx] += 1
        if score > self.pipes_passed[idx]:
            self.pipes_passed[idx] = score
        self.last_dist_to_gap[idx] = pipe_center - bird_y

        inputs = normalize_flappy_inputs(
            bird_y=bird_y,
            dist_to_pipe=dist_to_pipe,
            pipe_center=pipe_center,
            velocity=velocity,
            canvas_height=canvas_height,
            canvas_width=canvas_width,
        )
        return bool(self.networks[idx].feed_forward(inputs))

    def report_dead(
        self,
        bird_index: int,
        score: int = 0,
        dist_to_gap=None,
        hit_boundary: bool = False,
    ):
        idx = int(bird_index)
        if idx < 0 or idx >= len(self.population.genomes):
            return

        self.dead[idx] = True
        self.pipes_passed[idx] = max(self.pipes_passed[idx], int(score))
        if dist_to_gap is not None:
            self.last_dist_to_gap[idx] = float(dist_to_gap)
        self.hit_boundary[idx] = bool(hit_boundary)

        genome = self.population.genomes[idx]
        fitness = evaluate_genome(
            genome,
            frames_survived=self.frames[idx],
            pipes_passed=self.pipes_passed[idx],
            dist_to_gap=self.last_dist_to_gap[idx],
            hit_boundary=self.hit_boundary[idx],
            config=self.fitness_config,
        )

        if self.pipes_passed[idx] > self.best_score:
            self.best_score = self.pipes_passed[idx]
        if fitness > self.best_fitness:
            self.best_fitness = fitness

    def get_alive_count(self) -> int:
        return sum(1 for is_dead in self.dead if not is_dead)

    def get_best_value(self) -> float:
        return round(self.best_fitness, 1)

    def next_gen(self):
        # Ensure any genomes not explicitly reported via report_dead are evaluated.
        for idx, genome in enumerate(self.population.genomes):
            if not self.dead[idx]:
                evaluate_genome(
                    genome,
                    frames_survived=self.frames[idx],
                    pipes_passed=self.pipes_passed[idx],
                    dist_to_gap=self.last_dist_to_gap[idx],
                    hit_boundary=self.hit_boundary[idx],
                    config=self.fitness_config,
                )
                if genome.fitness > self.best_fitness:
                    self.best_fitness = genome.fitness

        self.population.next_generation()
        self._prepare_generation()
        print(
            f"Generation {self.population.generation} | "
            f"Species: {len(self.population.species)} | "
            f"Best Fitness: {self.best_fitness:.2f}"
        )


ai_runner = NeatRunner(pop_size=50, mutation_rate=0.1, max_staleness=15)


def ai_decision(data, bird_index):
    return ai_runner.decide(data, bird_index)


def report_dead(bird_index, score=0, dist_to_gap=None, hit_boundary=False):
    ai_runner.report_dead(bird_index, score, dist_to_gap, hit_boundary)


def reset_population(config=None):
    pop_size = int(_attr(config, "popSize", 50))
    mutation_rate = float(_attr(config, "mutationRate", 0.1))
    max_staleness = int(_attr(config, "maxStaleness", 15))
    ai_runner.reset(
        pop_size=pop_size,
        mutation_rate=mutation_rate,
        max_staleness=max_staleness,
    )


def update_config(config=None):
    mutation_rate = _attr(config, "mutationRate", None)
    max_staleness = _attr(config, "maxStaleness", None)
    ai_runner.update_config(
        mutation_rate=float(mutation_rate) if mutation_rate is not None else None,
        max_staleness=int(max_staleness) if max_staleness is not None else None,
    )


# Bind onto window.aiBridge while preserving existing flags like isAiEnabled.
if not hasattr(window, "aiBridge"):
    window.aiBridge = {}

window.aiBridge.decide = ai_decision
window.aiBridge.reportDead = report_dead
window.aiBridge.getGen = lambda: ai_runner.population.generation
window.aiBridge.getAlive = lambda: ai_runner.get_alive_count()
window.aiBridge.getBest = lambda: ai_runner.get_best_value()
window.aiBridge.nextGen = ai_runner.next_gen
window.aiBridge.reset = reset_population
window.aiBridge.updateConfig = update_config
window.aiBridge.isReady = True

if hasattr(window, "dispatchEvent") and hasattr(window, "CustomEvent"):
    window.dispatchEvent(window.CustomEvent.new("aiBridgeReady"))
