"""Feed-forward NeuralNetwork phenotype built from a NEAT Genome."""

from node_gene import NodeGene
from utils import get_activation_fn


class NeuralNetwork:
    """Executable feed-forward neural network compiled from a Genome."""

    def __init__(self, genome=None, activation: str = "sigmoid"):
        self.nodes = {}
        self.connections = []
        self.execution_order = []
        self.input_ids = []
        self.bias_ids = []
        self.output_ids = []
        self.hidden_ids = []
        self.node_values = {}
        self.outgoing = {}
        self.activation = activation

        if genome is not None:
            self.build_from_genome(genome)

    @classmethod
    def from_genome(cls, genome, activation: str = "sigmoid"):
        """Construct and compile a NeuralNetwork from a Genome."""
        return cls(genome=genome, activation=activation)

    def build_from_genome(self, genome):
        """Populate network nodes/connections from `genome` and compute topological order."""
        self.nodes = {node_id: node.copy() for node_id, node in genome.nodes.items()}
        self.connections = [
            conn.copy()
            for conn in genome.connections.values()
            if conn.enabled and conn.in_node in self.nodes and conn.out_node in self.nodes
        ]

        ordered_nodes = sorted(self.nodes.values(), key=lambda n: (n.layer, n.id))
        self.input_ids = [n.id for n in ordered_nodes if n.type == NodeGene.INPUT]
        self.bias_ids = [n.id for n in ordered_nodes if n.type == NodeGene.BIAS]
        self.hidden_ids = [n.id for n in ordered_nodes if n.type == NodeGene.HIDDEN]
        self.output_ids = [n.id for n in ordered_nodes if n.type == NodeGene.OUTPUT]

        self.node_values = {node_id: 0.0 for node_id in self.nodes}
        self.outgoing = {node_id: [] for node_id in self.nodes}
        for conn in self.connections:
            self.outgoing[conn.in_node].append((conn.out_node, conn.weight))

        self.topological_sort()
        return self

    def topological_sort(self):
        """Compute safe feed-forward execution order using Kahn's algorithm."""
        in_degree = {node_id: 0 for node_id in self.nodes}
        adj = {node_id: [] for node_id in self.nodes}

        for conn in self.connections:
            adj[conn.in_node].append(conn.out_node)
            in_degree[conn.out_node] += 1

        def sort_key(nid):
            node = self.nodes[nid]
            return (node.layer, node.id)

        ready = sorted((nid for nid, deg in in_degree.items() if deg == 0), key=sort_key)
        order = []

        while ready:
            current = ready.pop(0)
            order.append(current)
            for neighbor in adj[current]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    ready.append(neighbor)
                    ready.sort(key=sort_key)

        # Fallback if a cycle is ever introduced outside standard layer ordering.
        if len(order) < len(self.nodes):
            seen = set(order)
            remaining = sorted((nid for nid in self.nodes if nid not in seen), key=sort_key)
            order.extend(remaining)

        self.execution_order = order
        return self.execution_order

    def activate_node(self, node, activation: str = None) -> float:
        """Apply activation function to a node's accumulated value (or raw float)."""
        act_fn = get_activation_fn(activation or self.activation)

        if isinstance(node, (int, float)) and not isinstance(node, bool):
            return act_fn(float(node))

        node_obj = self.nodes[node] if not isinstance(node, NodeGene) else node
        val = self.node_values.get(node_obj.id, 0.0)
        if node_obj.type in (NodeGene.INPUT, NodeGene.BIAS):
            return val

        activated = act_fn(val)
        self.node_values[node_obj.id] = activated
        return activated

    def predict(self, inputs, activation: str = None) -> list:
        """Evaluate inputs and return raw output node values."""
        if len(inputs) != len(self.input_ids):
            raise ValueError(
                f"Expected {len(self.input_ids)} inputs, got {len(inputs)}"
            )

        for nid in self.nodes:
            self.node_values[nid] = 0.0

        for nid, value in zip(self.input_ids, inputs):
            self.node_values[nid] = float(value)

        for nid in self.bias_ids:
            self.node_values[nid] = 1.0

        for nid in self.execution_order:
            node = self.nodes[nid]
            if node.type in (NodeGene.HIDDEN, NodeGene.OUTPUT):
                value = self.activate_node(node, activation=activation)
            else:
                value = self.node_values[nid]

            for out_id, weight in self.outgoing.get(nid, ()):
                self.node_values[out_id] += value * weight

        return [self.node_values[oid] for oid in self.output_ids]

    def feed_forward(
        self,
        inputs,
        threshold: float = 0.5,
        return_raw: bool = False,
        activation: str = None,
    ):
        """Run feed-forward inference and return flap decision (or raw outputs)."""
        outputs = self.predict(inputs, activation=activation)
        if return_raw:
            return outputs
        if not outputs:
            return False
        if len(outputs) == 1:
            return outputs[0] > threshold
        return outputs[0] > outputs[1]
