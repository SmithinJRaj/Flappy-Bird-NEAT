"""NEAT (NeuroEvolution of Augmenting Topologies) package."""

import os
import sys

# Person 1's modules (mutation.py, species.py) use bare sibling imports such as
# `from node_gene import NodeGene`. Ensure the package directory is on sys.path
# so both `from neat.population import Population` and bare imports work.
try:
    _NEAT_DIR = os.path.dirname(os.path.abspath(__file__))
    if _NEAT_DIR and _NEAT_DIR not in sys.path:
        sys.path.insert(0, _NEAT_DIR)
except Exception:
    # Browser environments like Brython manage sys.path directly.
    pass
