"""NEAT Population manager coordinating speciation, selection, and reproduction."""

from crossover import crossover
from fitness import evaluate_population
from genome import Genome
from innovation import InnovationTracker
from mutation import mutate
from selection import elitism_selection, tournament_selection
from species import Species
from utils import IdGenerator


class Population:
    """Manages a population of NEAT Genomes across generations."""

    def __init__(
        self,
        population_size: int = 50,
        num_inputs: int = 4,
        num_outputs: int = 1,
        include_bias: bool = True,
        compatibility_threshold: float = 3.0,
        c1: float = 1.0,
        c2: float = 1.0,
        c3: float = 0.4,
        max_staleness: int = 15,
        survival_threshold: float = 0.5,
        elitism: int = 1,
        weight_mutation_rate: float = 0.8,
        add_connection_rate: float = 0.05,
        add_node_rate: float = 0.03,
        activation: str = "sigmoid",
        auto_init: bool = True,
    ):
        self.population_size = max(1, int(population_size))
        self.num_inputs = int(num_inputs)
        self.num_outputs = int(num_outputs)
        self.include_bias = bool(include_bias)

        self.compatibility_threshold = float(compatibility_threshold)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.c3 = float(c3)
        self.max_staleness = int(max_staleness)
        self.survival_threshold = float(survival_threshold)
        self.elitism = max(0, int(elitism))

        self.weight_mutation_rate = float(weight_mutation_rate)
        self.add_connection_rate = float(add_connection_rate)
        self.add_node_rate = float(add_node_rate)
        self.activation = activation

        self.genomes = []
        self.species = []
        self.generation = 1
        self.best_genome = None
        self.innovation_tracker = InnovationTracker()

        self._genome_id_gen = IdGenerator(start=1)
        self._species_id_gen = IdGenerator(start=1)

        if auto_init:
            self.initialize_population()

    def initialize_population(self):
        """Create the initial population of minimal topologies and speciate them."""
        self.genomes = []
        self.species = []
        self.generation = 1
        self.best_genome = None
        self.innovation_tracker.reset()
        self._genome_id_gen.reset(1)
        self._species_id_gen.reset(1)

        for _ in range(self.population_size):
            genome = Genome.create_minimal(
                genome_id=self._genome_id_gen.next_id(),
                num_inputs=self.num_inputs,
                num_outputs=self.num_outputs,
                innovation_tracker=self.innovation_tracker,
                include_bias=self.include_bias,
                fully_connected=True,
            )
            self.genomes.append(genome)

        self.speciate()
        return self.genomes

    def evaluate_fitness(self, eval_fn=None, metrics_by_genome=None, config=None):
        """Evaluate fitness for all genomes and update `best_genome`."""
        scores = evaluate_population(
            self.genomes,
            eval_fn=eval_fn,
            metrics_by_genome=metrics_by_genome,
            config=config,
            activation=self.activation,
        )
        self._update_best_genome()
        return scores

    def _update_best_genome(self):
        """Record a copy of the highest-fitness genome observed."""
        if not self.genomes:
            return
        top = max(self.genomes, key=lambda g: g.fitness)
        if self.best_genome is None or top.fitness >= self.best_genome.fitness:
            self.best_genome = top.copy()

    def speciate(self):
        """Cluster `self.genomes` into compatible Species based on genetic distance."""
        for sp in self.species:
            sp.reset()
            if not hasattr(sp, "id"):
                sp.id = self._species_id_gen.next_id()

        for genome in self.genomes:
            placed = False
            for sp in self.species:
                dist = genome.distance(
                    sp.representative,
                    c1=self.c1,
                    c2=self.c2,
                    c3=self.c3,
                )
                if dist < self.compatibility_threshold:
                    sp.add_member(genome)
                    genome.species_id = sp.id
                    placed = True
                    break

            if not placed:
                new_sp = Species(genome)
                new_sp.id = self._species_id_gen.next_id()
                new_sp.add_member(genome)
                genome.species_id = new_sp.id
                self.species.append(new_sp)

        self.species = [sp for sp in self.species if len(sp.members) > 0]
        return self.species

    def sort_species(self):
        """Sort members inside each species and rank species by best/average fitness."""
        for sp in self.species:
            sp.sort_members()
            sp.calculate_average_fitness()

        self.species.sort(
            key=lambda sp: (sp.best_fitness, sp.average_fitness),
            reverse=True,
        )
        self._update_best_genome()
        return self.species

    def remove_stale_species(self):
        """Drop species that have not improved for `max_staleness` generations."""
        if len(self.species) <= 1:
            return self.species

        best_id = self.best_genome.id if self.best_genome is not None else None
        surviving = []
        for sp in self.species:
            contains_best = best_id is not None and any(g.id == best_id for g in sp.members)
            if sp.staleness < self.max_staleness or contains_best:
                surviving.append(sp)

        if not surviving:
            # Always keep the single strongest species to prevent total extinction.
            surviving = [max(self.species, key=lambda sp: sp.best_fitness)]

        self.species = surviving
        return self.species

    def _breed_from_species(self, sp: Species):
        """Breed one child from `sp`, respecting Population's mutation rates."""
        uses_default_rates = (
            abs(self.weight_mutation_rate - 0.8) < 1e-9
            and abs(self.add_connection_rate - 0.05) < 1e-9
            and abs(self.add_node_rate - 0.03) < 1e-9
        )
        if uses_default_rates:
            return sp.breed_child(self.innovation_tracker)

        if len(sp.members) == 1:
            child = sp.members[0].copy()
        else:
            parent1 = tournament_selection(sp)
            parent2 = tournament_selection(sp)
            if parent2.fitness > parent1.fitness:
                parent1, parent2 = parent2, parent1
            child = crossover(parent1, parent2)

        mutate(
            child,
            self.innovation_tracker,
            weight_mutation_rate=self.weight_mutation_rate,
            add_connection_rate=self.add_connection_rate,
            add_node_rate=self.add_node_rate,
        )
        return child

    def reproduce(self):
        """Cull weak genomes and breed the next generation up to `population_size`."""
        if not self.species:
            return self.initialize_population()

        new_genomes = []

        # Preserve global elites unchanged so peak performance never regresses.
        if self.elitism > 0 and self.genomes:
            ranked_all = sorted(self.genomes, key=lambda g: g.fitness, reverse=True)
            for elite in ranked_all[: min(self.elitism, self.population_size)]:
                clone = elite.copy()
                clone.id = self._genome_id_gen.next_id()
                clone.fitness = 0
                new_genomes.append(clone)

        # Preserve the champion of each large species (>= 5 members).
        for sp in self.species:
            if len(new_genomes) >= self.population_size:
                break
            if len(sp.members) >= 5:
                champ = elitism_selection(sp, elite_size=1)[0].copy()
                champ.id = self._genome_id_gen.next_id()
                champ.fitness = 0
                champ.species_id = getattr(sp, "id", None)
                new_genomes.append(champ)

        # Cull bottom performers within each species before breeding.
        for sp in self.species:
            sp.cull(self.survival_threshold)

        remaining_slots = self.population_size - len(new_genomes)
        if remaining_slots <= 0:
            self.genomes = new_genomes[: self.population_size]
            return self.genomes

        total_avg_fitness = sum(max(0.0, sp.average_fitness) for sp in self.species)
        allocations = []

        if total_avg_fitness > 0:
            for sp in self.species:
                share = (max(0.0, sp.average_fitness) / total_avg_fitness) * remaining_slots
                allocations.append(int(share))
        else:
            base = remaining_slots // len(self.species)
            allocations = [base for _ in self.species]

        # Distribute any rounding remainder to top-ranked species.
        assigned = sum(allocations)
        idx = 0
        while assigned < remaining_slots:
            allocations[idx % len(allocations)] += 1
            assigned += 1
            idx += 1

        for sp, count in zip(self.species, allocations):
            for _ in range(count):
                child = self._breed_from_species(sp)
                child.id = self._genome_id_gen.next_id()
                child.fitness = 0
                child.species_id = getattr(sp, "id", None)
                new_genomes.append(child)

        self.genomes = new_genomes[: self.population_size]
        return self.genomes

    def next_generation(self, eval_fn=None, metrics_by_genome=None, config=None):
        """Run one complete NEAT evolution cycle and advance to the next generation."""
        self.evaluate_fitness(
            eval_fn=eval_fn,
            metrics_by_genome=metrics_by_genome,
            config=config,
        )

        # If caller modified genomes directly without speciating first, sync species.
        species_member_ids = {g.id for sp in self.species for g in sp.members}
        genome_ids = {g.id for g in self.genomes}
        if not self.species or species_member_ids != genome_ids:
            self.speciate()

        self.sort_species()
        self.remove_stale_species()
        self.reproduce()
        self.speciate()
        self.generation += 1
        return self.genomes
