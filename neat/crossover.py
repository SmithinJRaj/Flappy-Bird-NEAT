"""NEAT crossover operator aligned with innovation numbers."""

import random


def crossover(parent1, parent2, disabled_inherit_prob: float = 0.75, child_id=None):
    """Create a child Genome by aligning matching, disjoint, and excess genes.

    Matches Person 1's `Species.breed_child` expectation (`crossover(parent1, parent2)`).
    Matching genes are inherited randomly from either parent; disjoint and excess
    genes come from the fitter parent (or randomly from both if fitness is tied).
    """
    from genome import Genome

    if parent2.fitness > parent1.fitness:
        fitter, other = parent2, parent1
    else:
        fitter, other = parent1, parent2

    equal_fitness = parent1.fitness == parent2.fitness
    target_id = fitter.id if child_id is None else child_id
    child = Genome(target_id)

    # Inherit base topology nodes from the fitter parent first.
    for node_id, node in fitter.nodes.items():
        child.nodes[node_id] = node.copy()

    all_innovations = sorted(set(fitter.connections.keys()) | set(other.connections.keys()))

    for innov in all_innovations:
        in_fitter = innov in fitter.connections
        in_other = innov in other.connections

        if in_fitter and in_other:
            conn_fitter = fitter.connections[innov]
            conn_other = other.connections[innov]
            chosen = conn_fitter if random.random() < 0.5 else conn_other
            child_conn = chosen.copy()

            if not conn_fitter.enabled or not conn_other.enabled:
                child_conn.enabled = random.random() >= disabled_inherit_prob
            else:
                child_conn.enabled = True

            _ensure_connection_nodes(child, child_conn, fitter, other)
            child.connections[innov] = child_conn

        elif in_fitter:
            child_conn = fitter.connections[innov].copy()
            _ensure_connection_nodes(child, child_conn, fitter, other)
            child.connections[innov] = child_conn

        elif equal_fitness and in_other:
            if random.random() < 0.5:
                child_conn = other.connections[innov].copy()
                _ensure_connection_nodes(child, child_conn, other, fitter)
                child.connections[innov] = child_conn

    return child


def _ensure_connection_nodes(child, conn, primary_parent, secondary_parent):
    """Guarantee that endpoint NodeGenes for `conn` exist in `child.nodes`."""
    for node_id in (conn.in_node, conn.out_node):
        if node_id not in child.nodes:
            if node_id in primary_parent.nodes:
                child.nodes[node_id] = primary_parent.nodes[node_id].copy()
            elif node_id in secondary_parent.nodes:
                child.nodes[node_id] = secondary_parent.nodes[node_id].copy()
