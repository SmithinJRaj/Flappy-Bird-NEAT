"""Fitness evaluation helpers for NEAT genomes and populations."""

class FitnessConfig:
    """Tunable weights for Flappy Bird fitness scoring."""

    def __init__(
        self,
        frame_reward: float = 0.1,
        pipe_reward: float = 15.0,
        center_bonus_weight: float = 2.0,
        boundary_penalty: float = 1.0,
        min_fitness: float = 0.0,
    ):
        self.frame_reward = frame_reward
        self.pipe_reward = pipe_reward
        self.center_bonus_weight = center_bonus_weight
        self.boundary_penalty = boundary_penalty
        self.min_fitness = min_fitness


def compute_fitness(
    frames_survived: int = 0,
    pipes_passed: int = 0,
    dist_to_gap: float = None,
    max_gap_distance: float = 256.0,
    hit_boundary: bool = False,
    config: FitnessConfig = None,
) -> float:
    """Compute a non-negative fitness score from Flappy Bird performance metrics."""
    cfg = config or FitnessConfig()
    score = (
        float(frames_survived) * cfg.frame_reward
        + float(pipes_passed) * cfg.pipe_reward
    )

    if dist_to_gap is not None and max_gap_distance > 0:
        closeness = max(0.0, 1.0 - (abs(float(dist_to_gap)) / float(max_gap_distance)))
        score += closeness * cfg.center_bonus_weight

    if hit_boundary:
        score -= cfg.boundary_penalty

    return max(cfg.min_fitness, score)


def evaluate_genome(
    genome,
    eval_fn=None,
    frames_survived: int = 0,
    pipes_passed: int = 0,
    dist_to_gap: float = None,
    max_gap_distance: float = 256.0,
    hit_boundary: bool = False,
    config: FitnessConfig = None,
    activation: str = "sigmoid",
) -> float:
    """Evaluate a single Genome using either `eval_fn` or simulation metrics."""
    cfg = config or FitnessConfig()

    if eval_fn is not None:
        network = genome.build_network(activation=activation)
        raw_fitness = eval_fn(genome, network)
        genome.fitness = max(cfg.min_fitness, float(raw_fitness))
        return genome.fitness

    genome.fitness = compute_fitness(
        frames_survived=frames_survived,
        pipes_passed=pipes_passed,
        dist_to_gap=dist_to_gap,
        max_gap_distance=max_gap_distance,
        hit_boundary=hit_boundary,
        config=cfg,
    )
    return genome.fitness


def evaluate_population(
    population,
    eval_fn=None,
    metrics_by_genome=None,
    config: FitnessConfig = None,
    activation: str = "sigmoid",
) -> list:
    """Evaluate all genomes in a Population or iterable of Genomes."""
    cfg = config or FitnessConfig()
    genomes = population.genomes if hasattr(population, "genomes") else list(population)
    scores = []

    for idx, genome in enumerate(genomes):
        if eval_fn is not None:
            score = evaluate_genome(
                genome,
                eval_fn=eval_fn,
                config=cfg,
                activation=activation,
            )
        elif metrics_by_genome is not None:
            if isinstance(metrics_by_genome, dict):
                metrics = metrics_by_genome.get(genome.id, metrics_by_genome.get(idx, {}))
            else:
                metrics = metrics_by_genome[idx] if idx < len(metrics_by_genome) else {}
            score = evaluate_genome(
                genome,
                frames_survived=metrics.get("frames_survived", 0),
                pipes_passed=metrics.get("pipes_passed", 0),
                dist_to_gap=metrics.get("dist_to_gap"),
                max_gap_distance=metrics.get("max_gap_distance", 256.0),
                hit_boundary=metrics.get("hit_boundary", False),
                config=cfg,
                activation=activation,
            )
        else:
            genome.fitness = max(cfg.min_fitness, float(genome.fitness))
            score = genome.fitness

        scores.append(score)

    return scores
