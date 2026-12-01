"""Utility helpers for NEAT execution, normalization, activations, and serialization."""

import math


def clamp(value: float, min_val: float, max_val: float) -> float:
    """Clamp a numeric value to the inclusive range [min_val, max_val]."""
    if value < min_val:
        return min_val
    if value > max_val:
        return max_val
    return value


def sigmoid(x: float) -> float:
    """Numerically safe standard logistic sigmoid activation."""
    x = clamp(float(x), -60.0, 60.0)
    return 1.0 / (1.0 + math.exp(-x))


def steepened_sigmoid(x: float) -> float:
    """NEAT paper's steepened sigmoid (slope 4.9) clamped against overflow."""
    x = clamp(float(x) * 4.9, -60.0, 60.0)
    return 1.0 / (1.0 + math.exp(-x))


def tanh(x: float) -> float:
    """Hyperbolic tangent activation."""
    return math.tanh(float(x))


def relu(x: float) -> float:
    """Rectified Linear Unit activation."""
    return float(x) if x > 0.0 else 0.0


def step(x: float, threshold: float = 0.0) -> float:
    """Binary step activation."""
    return 1.0 if x > threshold else 0.0


ACTIVATION_FUNCTIONS = {
    "sigmoid": sigmoid,
    "steepened_sigmoid": steepened_sigmoid,
    "tanh": tanh,
    "relu": relu,
    "step": step,
}


def get_activation_fn(name: str = "sigmoid"):
    """Return the activation function matching `name`."""
    key = (name or "sigmoid").lower()
    if key not in ACTIVATION_FUNCTIONS:
        raise ValueError(f"Unknown activation function: {name!r}")
    return ACTIVATION_FUNCTIONS[key]


def normalize_flappy_inputs(
    bird_y: float,
    dist_to_pipe: float,
    pipe_center: float,
    velocity: float,
    canvas_height: float = 512.0,
    canvas_width: float = 325.0,
    max_velocity: float = 10.0,
) -> list:
    """Normalize raw Flappy Bird state into bounded neural-network inputs.

    Inputs returned (length 4):
      0: bird_y normalized to [0, 1]
      1: signed vertical offset (pipe_center - bird_y) / canvas_height in [-1, 1]
      2: horizontal distance to next pipe normalized by canvas_width
      3: vertical velocity normalized by max_velocity in [-1, 1]
    """
    height = float(canvas_height) if canvas_height else 512.0
    width = float(canvas_width) if canvas_width else 325.0
    vel_scale = float(max_velocity) if max_velocity else 10.0

    bird_y_norm = clamp(float(bird_y) / height, 0.0, 1.0)
    delta_y_norm = clamp((float(pipe_center) - float(bird_y)) / height, -1.0, 1.0)
    dist_norm = clamp(float(dist_to_pipe) / width, -0.5, 1.5)
    vel_norm = clamp(float(velocity) / vel_scale, -1.0, 1.0)

    return [bird_y_norm, delta_y_norm, dist_norm, vel_norm]


class IdGenerator:
    """Simple monotonic integer ID generator."""

    def __init__(self, start: int = 1):
        self._next = int(start)

    def next_id(self) -> int:
        val = self._next
        self._next += 1
        return val

    def ensure_min(self, value: int) -> None:
        if value >= self._next:
            self._next = int(value) + 1

    def reset(self, start: int = 1) -> None:
        self._next = int(start)


def genome_to_dict(genome) -> dict:
    """Serialize a Genome into plain JSON-compatible Python primitives."""
    return {
        "id": genome.id,
        "fitness": genome.fitness,
        "species_id": genome.species_id,
        "nodes": [
            {"id": n.id, "type": n.type, "layer": n.layer}
            for n in sorted(genome.nodes.values(), key=lambda node: node.id)
        ],
        "connections": [
            {
                "in_node": c.in_node,
                "out_node": c.out_node,
                "weight": c.weight,
                "innovation": c.innovation,
                "enabled": c.enabled,
            }
            for c in sorted(genome.connections.values(), key=lambda conn: conn.innovation)
        ],
    }


def genome_from_dict(data: dict):
    """Reconstruct a Genome from a dictionary produced by `genome_to_dict`."""
    from connection_gene import ConnectionGene
    from genome import Genome
    from node_gene import NodeGene

    genome = Genome(data["id"])
    genome.fitness = data.get("fitness", 0)
    genome.species_id = data.get("species_id")

    for node_data in data.get("nodes", []):
        node = NodeGene(
            node_id=node_data["id"],
            node_type=node_data["type"],
            layer=node_data.get("layer", 0.0),
        )
        genome.nodes[node.id] = node

    for conn_data in data.get("connections", []):
        conn = ConnectionGene(
            in_node=conn_data["in_node"],
            out_node=conn_data["out_node"],
            weight=conn_data["weight"],
            innovation=conn_data["innovation"],
            enabled=conn_data.get("enabled", True),
        )
        genome.connections[conn.innovation] = conn

    return genome
