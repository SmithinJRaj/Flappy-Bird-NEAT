"""Genome genotype representation and NEAT operations."""

import random

from connection_gene import ConnectionGene
from crossover import crossover as neat_crossover
from mutation import (
    add_connection_mutation,
    add_node_mutation,
    mutate as neat_mutate,
    mutate_weights,
)
from neural_network import NeuralNetwork
from node_gene import NodeGene


class Genome:
    """Genotype storing NodeGenes, ConnectionGenes, fitness, and species ID."""

    def __init__(self, genome_id):
        self.id = genome_id
        self.nodes = {}          # Key: node_id, Value: NodeGene object
        self.connections = {}    # Key: innovation_number, Value: ConnectionGene object
        self.fitness = 0
        self.species_id = None

    def add_node(self, node, node_type: str = None, layer: float = 0.0):
        """Add a NodeGene instance (or construct one from id, type, layer)."""
        if isinstance(node, NodeGene):
            node_gene = node
        else:
            if node_type is None:
                raise ValueError("node_type is required when passing a node ID")
            node_gene = NodeGene(node_id=node, node_type=node_type, layer=layer)
        self.nodes[node_gene.id] = node_gene
        return node_gene

    def add_connection(
        self,
        connection,
        out_node: int = None,
        weight: float = None,
        innovation: int = None,
        enabled: bool = True,
    ):
        """Add a ConnectionGene instance (or construct one from parameters)."""
        if isinstance(connection, ConnectionGene):
            conn_gene = connection
        else:
            if out_node is None or weight is None or innovation is None:
                raise ValueError(
                    "out_node, weight, and innovation are required when passing in_node"
                )
            conn_gene = ConnectionGene(
                in_node=connection,
                out_node=out_node,
                weight=weight,
                innovation=innovation,
                enabled=enabled,
            )
        self.connections[conn_gene.innovation] = conn_gene
        return conn_gene

    def copy(self):
        """Return a deep copy of the genome for mutations/crossover."""
        new_genome = Genome(self.id)
        for node_id, node in self.nodes.items():
            new_genome.nodes[node_id] = node.copy()
        for innov, conn in self.connections.items():
            new_genome.connections[innov] = conn.copy()
        new_genome.fitness = self.fitness
        new_genome.species_id = self.species_id
        return new_genome

    def mutate(
        self,
        innovation_tracker,
        weight_mutation_rate: float = 0.8,
        add_connection_rate: float = 0.05,
        add_node_rate: float = 0.03,
    ):
        """Apply weight, add-connection, and add-node mutations via Person 1's ops."""
        neat_mutate(
            self,
            innovation_tracker,
            weight_mutation_rate=weight_mutation_rate,
            add_connection_rate=add_connection_rate,
            add_node_rate=add_node_rate,
        )
        return self

    def mutate_weights(self):
        """Mutate connection weights in place."""
        mutate_weights(self)

    def mutate_add_connection(self, innovation_tracker):
        """Add a new feed-forward connection mutation in place."""
        add_connection_mutation(self, innovation_tracker)

    def mutate_add_node(self, innovation_tracker):
        """Split an enabled connection with a new hidden node in place."""
        add_node_mutation(self, innovation_tracker)

    def crossover(self, other_parent, disabled_inherit_prob: float = 0.75):
        """Produce an offspring Genome by crossing over with `other_parent`."""
        return neat_crossover(
            self,
            other_parent,
            disabled_inherit_prob=disabled_inherit_prob,
        )

    def distance(self, other, c1: float = 1.0, c2: float = 1.0, c3: float = 0.4) -> float:
        """Compute NEAT compatibility distance delta between two genomes."""
        if not self.connections and not other.connections:
            return 0.0

        innov1 = self.connections
        innov2 = other.connections

        max_innov1 = max(innov1.keys()) if innov1 else 0
        max_innov2 = max(innov2.keys()) if innov2 else 0
        threshold_innov = min(max_innov1, max_innov2)

        matching = 0
        disjoint = 0
        excess = 0
        weight_diff_sum = 0.0

        all_innovs = set(innov1.keys()) | set(innov2.keys())
        for innov in all_innovs:
            in_1 = innov in innov1
            in_2 = innov in innov2
            if in_1 and in_2:
                matching += 1
                weight_diff_sum += abs(innov1[innov].weight - innov2[innov].weight)
            else:
                if innov > threshold_innov:
                    excess += 1
                else:
                    disjoint += 1

        max_genes = max(len(innov1), len(innov2))
        n = 1 if max_genes < 20 else max_genes
        avg_weight_diff = (weight_diff_sum / matching) if matching > 0 else 0.0

        return (c1 * excess / n) + (c2 * disjoint / n) + (c3 * avg_weight_diff)

    def build_network(self, activation: str = "sigmoid") -> NeuralNetwork:
        """Build an executable feed-forward NeuralNetwork from this genome."""
        return NeuralNetwork(self, activation=activation)

    @classmethod
    def create_minimal(
        cls,
        genome_id,
        num_inputs: int,
        num_outputs: int,
        innovation_tracker=None,
        include_bias: bool = True,
        fully_connected: bool = True,
    ):
        """Create a minimal starting Genome with input, optional bias, and output nodes."""
        genome = cls(genome_id)
        next_node_id = 0

        input_ids = []
        for _ in range(num_inputs):
            genome.add_node(NodeGene(next_node_id, NodeGene.INPUT, layer=0.0))
            input_ids.append(next_node_id)
            next_node_id += 1

        if include_bias:
            genome.add_node(NodeGene(next_node_id, NodeGene.BIAS, layer=0.0))
            input_ids.append(next_node_id)
            next_node_id += 1

        output_ids = []
        for _ in range(num_outputs):
            genome.add_node(NodeGene(next_node_id, NodeGene.OUTPUT, layer=1.0))
            output_ids.append(next_node_id)
            next_node_id += 1

        if fully_connected:
            local_innov = 1
            for in_id in input_ids:
                for out_id in output_ids:
                    if innovation_tracker is not None:
                        innov = innovation_tracker.get_innovation(in_id, out_id)
                    else:
                        innov = local_innov
                        local_innov += 1
                    genome.add_connection(
                        ConnectionGene(
                            in_node=in_id,
                            out_node=out_id,
                            weight=random.uniform(-1.0, 1.0),
                            innovation=innov,
                            enabled=True,
                        )
                    )

        return genome

    def __repr__(self):
        return (
            f"Genome(id={self.id}, nodes={len(self.nodes)}, "
            f"connections={len(self.connections)}, fitness={self.fitness:.4f}, "
            f"species_id={self.species_id})"
        )
