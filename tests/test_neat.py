"""Unit and integration tests for the Flappy Bird NEAT engine and Brython bridge."""

import os
import random
import sys
import types
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from neat.connection_gene import ConnectionGene
from neat.crossover import crossover
from neat.fitness import FitnessConfig, evaluate_genome, evaluate_population
from neat.genome import Genome
from neat.innovation import InnovationTracker
from neat.neural_network import NeuralNetwork
from neat.node_gene import NodeGene
from neat.population import Population
from neat.utils import (
    genome_from_dict,
    genome_to_dict,
    normalize_flappy_inputs,
    relu,
    sigmoid,
    tanh,
)


class TestUtils(unittest.TestCase):
    def test_activations_and_overflow_safety(self):
        self.assertAlmostEqual(sigmoid(0.0), 0.5)
        self.assertGreater(sigmoid(1000.0), 0.999999)
        self.assertLess(sigmoid(-1000.0), 1e-6)
        self.assertAlmostEqual(tanh(0.0), 0.0)
        self.assertEqual(relu(-2.5), 0.0)
        self.assertEqual(relu(3.5), 3.5)

    def test_normalize_flappy_inputs(self):
        norm = normalize_flappy_inputs(
            bird_y=256.0,
            dist_to_pipe=162.5,
            pipe_center=128.0,
            velocity=5.0,
            canvas_height=512.0,
            canvas_width=325.0,
        )
        self.assertEqual(len(norm), 4)
        self.assertAlmostEqual(norm[0], 0.5)
        self.assertAlmostEqual(norm[1], -0.25)
        self.assertAlmostEqual(norm[2], 0.5)
        self.assertAlmostEqual(norm[3], 0.5)

    def test_genome_serialization_roundtrip(self):
        tracker = InnovationTracker()
        g = Genome.create_minimal(7, num_inputs=2, num_outputs=1, innovation_tracker=tracker)
        g.fitness = 42.5
        g.species_id = 3
        data = genome_to_dict(g)
        restored = genome_from_dict(data)
        self.assertEqual(restored.id, 7)
        self.assertEqual(restored.fitness, 42.5)
        self.assertEqual(restored.species_id, 3)
        self.assertEqual(set(restored.nodes.keys()), set(g.nodes.keys()))
        self.assertEqual(set(restored.connections.keys()), set(g.connections.keys()))


class TestGenomeAndCrossover(unittest.TestCase):
    def test_genome_add_copy_mutate_and_distance(self):
        random.seed(42)
        tracker = InnovationTracker()
        g1 = Genome.create_minimal(1, num_inputs=4, num_outputs=1, innovation_tracker=tracker)
        self.assertEqual(len(g1.nodes), 6)  # 4 inputs + 1 bias + 1 output
        self.assertEqual(len(g1.connections), 5)

        g2 = g1.copy()
        g2.species_id = 2
        self.assertAlmostEqual(g1.distance(g2), 0.0)

        g2.mutate(tracker, weight_mutation_rate=1.0, add_connection_rate=0.0, add_node_rate=1.0)
        self.assertGreater(len(g2.nodes), len(g1.nodes))
        self.assertGreater(g1.distance(g2), 0.0)

    def test_crossover_inherits_fitter_disjoint_and_excess(self):
        random.seed(7)
        p1 = Genome(1)
        p2 = Genome(2)
        for g in (p1, p2):
            g.add_node(0, NodeGene.INPUT, 0.0)
            g.add_node(1, NodeGene.OUTPUT, 1.0)

        p1.add_connection(0, 1, weight=2.0, innovation=1, enabled=True)
        p2.add_connection(0, 1, weight=-2.0, innovation=1, enabled=True)

        p1.add_node(2, NodeGene.HIDDEN, 0.5)
        p1.add_connection(0, 2, weight=1.0, innovation=2, enabled=True)
        p1.add_connection(2, 1, weight=1.5, innovation=3, enabled=True)

        p2.add_node(3, NodeGene.HIDDEN, 0.5)
        p2.add_connection(0, 3, weight=0.5, innovation=4, enabled=True)

        p1.fitness = 20.0
        p2.fitness = 5.0

        child = crossover(p1, p2)
        self.assertIn(1, child.connections)
        self.assertIn(2, child.connections)
        self.assertIn(3, child.connections)
        self.assertNotIn(4, child.connections)
        self.assertIn(2, child.nodes)


class TestNeuralNetwork(unittest.TestCase):
    def test_topological_sort_and_feed_forward_with_hidden_node(self):
        g = Genome(1)
        g.add_node(0, NodeGene.INPUT, 0.0)
        g.add_node(1, NodeGene.BIAS, 0.0)
        g.add_node(2, NodeGene.HIDDEN, 0.5)
        g.add_node(3, NodeGene.OUTPUT, 1.0)

        # Input(0) -> Hidden(2) -> Output(3); disabled direct Input(0) -> Output(3)
        g.add_connection(0, 2, weight=2.0, innovation=1, enabled=True)
        g.add_connection(1, 2, weight=-0.5, innovation=2, enabled=True)
        g.add_connection(2, 3, weight=3.0, innovation=3, enabled=True)
        g.add_connection(0, 3, weight=-10.0, innovation=4, enabled=False)

        net = g.build_network(activation="sigmoid")
        self.assertLess(net.execution_order.index(0), net.execution_order.index(2))
        self.assertLess(net.execution_order.index(2), net.execution_order.index(3))

        # Manual calculation:
        # hidden_raw = 1.0 * 2.0 + 1.0 * (-0.5) = 1.5 -> sigmoid(1.5)
        # output_raw = sigmoid(1.5) * 3.0 -> sigmoid(output_raw) > 0.5
        expected_hidden = sigmoid(1.5)
        expected_out = sigmoid(expected_hidden * 3.0)
        raw = net.feed_forward([1.0], return_raw=True)
        self.assertAlmostEqual(raw[0], expected_out, places=6)
        self.assertTrue(net.feed_forward([1.0]))

        # Cycle safety fallback should not hang or raise
        g.add_connection(3, 2, weight=1.0, innovation=5, enabled=True)
        cyclic_net = NeuralNetwork(g)
        self.assertEqual(len(cyclic_net.execution_order), 4)


class TestFitnessAndPopulation(unittest.TestCase):
    def test_fitness_evaluation(self):
        g = Genome.create_minimal(1, num_inputs=4, num_outputs=1)
        cfg = FitnessConfig(frame_reward=0.1, pipe_reward=10.0, center_bonus_weight=2.0)
        score = evaluate_genome(
            g,
            frames_survived=100,
            pipes_passed=2,
            dist_to_gap=0.0,
            config=cfg,
        )
        self.assertAlmostEqual(score, 10.0 + 20.0 + 2.0)
        self.assertAlmostEqual(g.fitness, score)

    def test_population_evolution_loop(self):
        random.seed(123)
        pop = Population(population_size=30, num_inputs=2, num_outputs=1, max_staleness=5)
        self.assertEqual(len(pop.genomes), 30)
        self.assertGreaterEqual(len(pop.species), 1)

        def xor_eval(genome, net):
            cases = [([0.0, 0.0], 0.0), ([0.0, 1.0], 1.0), ([1.0, 0.0], 1.0), ([1.0, 1.0], 0.0)]
            err = 0.0
            for x, y in cases:
                out = net.feed_forward(x, return_raw=True)[0]
                err += (out - y) ** 2
            return max(0.0, 4.0 - err)

        first_scores = pop.evaluate_fitness(eval_fn=xor_eval)
        self.assertEqual(len(first_scores), 30)

        for _ in range(10):
            pop.next_generation(eval_fn=xor_eval)

        self.assertEqual(pop.generation, 11)
        self.assertEqual(len(pop.genomes), 30)
        self.assertIsNotNone(pop.best_genome)
        self.assertGreater(pop.best_genome.fitness, 2.0)

    def test_remove_stale_species_never_empties_population(self):
        pop = Population(population_size=10, num_inputs=2, num_outputs=1, max_staleness=2)
        for sp in pop.species:
            sp.staleness = 99
        pop.remove_stale_species()
        self.assertGreaterEqual(len(pop.species), 1)

    def test_brain_brython_bridge_mocked(self):
        # Mock Brython's `browser.window` and load src/brain.py
        dispatched_events = []

        class DummyCustomEvent:
            @staticmethod
            def new(name):
                return name

        class DummyWindow:
            aiBridge = types.SimpleNamespace(isAiEnabled=True, isReady=False)
            CustomEvent = DummyCustomEvent

            @staticmethod
            def dispatchEvent(evt):
                dispatched_events.append(evt)

        fake_browser = types.ModuleType("browser")
        fake_browser.window = DummyWindow()
        sys.modules["browser"] = fake_browser
        try:
            import importlib.util

            brain_path = os.path.join(ROOT_DIR, "src", "brain.py")
            spec = importlib.util.spec_from_file_location("brain", brain_path)
            brain_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(brain_mod)

            bridge = DummyWindow.aiBridge
            self.assertTrue(bridge.isReady)
            self.assertIn("aiBridgeReady", dispatched_events)
            bridge.reset({"popSize": 12, "mutationRate": 0.2, "maxStaleness": 10})
            self.assertEqual(bridge.getGen(), 1)
            self.assertEqual(bridge.getAlive(), 12)

            decision = bridge.decide(
                {"birdY": 250, "distToPipe": 120, "pipeCenter": 200, "velocity": 1.0, "score": 1},
                0,
            )
            self.assertIsInstance(decision, bool)

            for i in range(12):
                bridge.reportDead(i, 1, 10.0, False)
            self.assertEqual(bridge.getAlive(), 0)
            self.assertGreater(bridge.getBest(), 0)

            bridge.nextGen()
            self.assertEqual(bridge.getGen(), 2)
            self.assertEqual(bridge.getAlive(), 12)
        finally:
            sys.modules.pop("browser", None)


if __name__ == "__main__":
    unittest.main(verbosity=2)
