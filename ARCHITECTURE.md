# NEAT & System Architecture

This document describes the complete architecture of the **Flappy Bird + NEAT** system in this repository: how the HTML5 Canvas game engine, the Brython bridge, and the Python NeuroEvolution of Augmenting Topologies (NEAT) backend interact end to end.

---

## 1. High-Level System Overview

The project separates real-time game rendering/physics (JavaScript) from neuroevolution and neural-network inference (Python), connected in the browser by **Brython 3.12.0** through `window.aiBridge`.

```mermaid
flowchart LR
    subgraph Browser["Frontend (HTML5 Canvas + ES Modules)"]
        UI["index.html & style/main.css\n(Menu, Sliders, Gen/Alive/Best HUD)"]
        Game["src/Game.js\n(gameloop, state machine, aiBridge host)"]
        Bird["src/Bird.js\n(physics, rotation, flap)"]
        Pipes["src/Pipes.js & src/utils.js\n(pipe spawn, score, AABB collision)"]
        UI <--> Game
        Game --> Bird
        Game --> Pipes
    end

    subgraph Bridge["Brython Bridge (src/brain.py)"]
        Runner["NeatRunner\n(pre-built networks, frame/score tracking)"]
        Norm["neat/utils.py\nnormalize_flappy_inputs()"]
        Runner --> Norm
    end

    subgraph NEAT["Python NEAT Engine (neat/)"]
        Pop["Population\n(population.py)"]
        Spec["Species & Selection\n(species.py, selection.py)"]
        Gen["Genome & Crossover\n(genome.py, crossover.py)"]
        Mut["Mutation & Innovation\n(mutation.py, innovation.py)"]
        Genes["NodeGene & ConnectionGene\n(node_gene.py, connection_gene.py)"]
        Net["NeuralNetwork\n(neural_network.py)"]
        Fit["Fitness\n(fitness.py)"]

        Pop --> Spec
        Pop --> Fit
        Pop --> Gen
        Spec --> Mut
        Spec --> Gen
        Gen --> Mut
        Gen --> Genes
        Gen --> Net
    end

    Game <-->|"window.aiBridge\n(decide, reportDead, nextGen, reset)"| Runner
    Runner --> Pop
    Runner --> Net
    Runner --> Fit
```

---

## 2. Core NEAT Algorithm Architecture (`neat/`)

NEAT evolves **both connection weights and network topology** simultaneously, starting from minimal feed-forward structures and adding complexity only when beneficial.

### 2.1 Genotype: Genes & Genomes

1. **Node Genes (`neat/node_gene.py` — `NodeGene`)**
   - Represents a neuron with `(id: int, type: str, layer: float)`.
   - Valid types:
     - `NodeGene.INPUT` (`layer = 0.0`)
     - `NodeGene.BIAS` (`layer = 0.0`)
     - `NodeGene.HIDDEN` (`0.0 < layer < 1.0`, assigned midway between split endpoints)
     - `NodeGene.OUTPUT` (`layer = 1.0`)

2. **Connection Genes (`neat/connection_gene.py` — `ConnectionGene`)**
   - Represents a directed weighted edge with `(in_node, out_node, weight, innovation, enabled=True)`.
   - `mutate_weight(perturb_chance=0.9, perturb_strength=0.5)`:
     - With 90% probability, perturbs `weight` by `uniform(-0.5, 0.5)`.
     - With 10% probability, resets `weight` to `uniform(-1, 1)`.

3. **Genome (`neat/genome.py` — `Genome`)**
   - Holds `nodes` (`{node_id: NodeGene}`), `connections` (`{innovation: ConnectionGene}`), `fitness`, and `species_id`.
   - `Genome.create_minimal(genome_id, num_inputs, num_outputs, innovation_tracker, include_bias=True, fully_connected=True)` builds the starting minimal topology: for Flappy Bird (`num_inputs=4`, `num_outputs=1`, `include_bias=True`), every genome begins with 6 nodes (4 inputs + 1 bias + 1 output) and 5 direct connections with random weights in `[-1.0, 1.0]`.

### 2.2 Global Historical Markings (`neat/innovation.py`)

- `InnovationTracker` maintains a monotonically increasing `current_innovation` counter and a `history` dictionary keyed by `(in_node, out_node)`.
- Whenever any genome introduces a new connection between `in_node` and `out_node`, `get_innovation(in_node, out_node)` returns the canonical innovation ID—reusing the existing ID if the same structural connection already occurred.
- This solves the **competing conventions problem**, allowing crossover and distance calculations to align homologous genes across different topologies in $O(E)$ time.

### 2.3 Mutation Operators (`neat/mutation.py`)

`Genome.mutate(innovation_tracker, weight_mutation_rate=0.8, add_connection_rate=0.05, add_node_rate=0.03)` orchestrates three independent mutation stages:

```mermaid
flowchart TD
    G["Genome"] --> W{"random() < weight_mutation_rate\n(default 0.80)"}
    W -->|Yes| MW["mutate_weights():\nPerturb (90%) or reset (10%)\neach connection weight"]
    W -->|No| C
    MW --> C{"random() < add_connection_rate\n(default 0.05)"}
    C -->|Yes| AC["add_connection_mutation():\nPick node1, node2 with node1.layer < node2.layer\nAdd new enabled ConnectionGene if absent"]
    C -->|No| N
    AC --> N{"random() < add_node_rate\n(default 0.03)"}
    N -->|Yes| AN["add_node_mutation():\nDisable old connection A -> B\nInsert HIDDEN node X at (A.layer + B.layer)/2\nAdd A -> X (w=1.0) and X -> B (w=old_weight)"]
    N -->|No| Done["Mutated Genome"]
    AN --> Done
```

- **Feed-forward invariant:** `add_connection_mutation` enforces `node1.layer < node2.layer`, guaranteeing acyclic feed-forward graphs without self-loops.
- **Weight-preserving split:** `add_node_mutation` sets the incoming weight to `1.0` and outgoing weight to `old_connection.weight` to minimize initial behavioral disruption when adding a hidden node.

### 2.4 Innovation-Aligned Crossover (`neat/crossover.py`)

`crossover(parent1, parent2, disabled_inherit_prob=0.75)` aligns `parent1.connections` and `parent2.connections` by innovation number:

- **Matching genes** (innovation present in both parents): randomly inherited from either parent. If the connection is disabled in either parent, it remains disabled in the child with probability `0.75` (`disabled_inherit_prob`).
- **Disjoint & excess genes** (innovation present in only one parent):
  - Inherited exclusively from the **fitter parent**.
  - If `parent1.fitness == parent2.fitness`, disjoint/excess genes from the other parent are inherited with 50% probability.
- Endpoint `NodeGene`s referenced by any inherited connection are automatically copied into `child.nodes`.

### 2.5 Phenotype Compilation & Inference (`neat/neural_network.py`)

`NeuralNetwork` compiles a `Genome` into an executable directed acyclic graph:

1. **`build_from_genome(genome)`**: Copies `NodeGene`s, filters `connections` to only `enabled` edges whose endpoints exist, partitions `input_ids`, `bias_ids`, `hidden_ids`, and `output_ids` sorted by `(layer, id)`, and builds an adjacency map.
2. **`topological_sort()`**: Runs **Kahn's algorithm** (with deterministic `(layer, id)` ordering for ready nodes). If a cycle is ever present in a custom genome, remaining nodes are appended in `(layer, id)` order as a safe fallback.
3. **`feed_forward(inputs, threshold=0.5, return_raw=False)`**:
   - Assigns normalized `inputs` to `INPUT` nodes and `1.0` to `BIAS` nodes.
   - Iterates `execution_order`: activates `HIDDEN` and `OUTPUT` nodes via `activate_node()` (default `sigmoid` clamped to `[-60, 60]` to prevent overflow; also supports `steepened_sigmoid`, `tanh`, `relu`, `step`), then propagates `node_value * weight` along outgoing enabled edges.
   - Returns `outputs[0] > threshold` as a boolean flap decision (or raw float outputs when `return_raw=True`).

### 2.6 Speciation & Compatibility Distance (`neat/genome.py`, `neat/species.py`)

To protect structural innovations from premature elimination before their weights are tuned, genomes are partitioned into **Species**:

- **Compatibility Distance (`Genome.distance`)**:

  $$\delta = \frac{c_1 \cdot E}{N} + \frac{c_2 \cdot D}{N} + c_3 \cdot \overline{W}$$

  where:
  - $E$ = number of **excess** genes (innovation $> \min(\max(I_1), \max(I_2))$)
  - $D$ = number of **disjoint** genes (unmatched innovation $\le \min(\max(I_1), \max(I_2))$)
  - $\overline{W}$ = average absolute weight difference of matching genes
  - $N = 1$ if $\max(|G_1|, |G_2|) < 20$, otherwise $\max(|G_1|, |G_2|)$
  - Default coefficients in `Population`: `c1 = 1.0`, `c2 = 1.0`, `c3 = 0.4`, `compatibility_threshold = 3.0`.

- **Species Management (`neat/species.py` — `Species`)**:
  - Each species maintains a `representative` genome, `members`, `best_fitness`, `average_fitness`, and `staleness`.
  - `sort_members()` sorts members by descending fitness and resets `staleness = 0` when `best_fitness` improves (otherwise increments `staleness += 1`).
  - `calculate_average_fitness()` computes mean member fitness (equivalent to explicit fitness sharing when allocating offspring slots proportionally across species).
  - `cull(survival_threshold=0.5)` removes the bottom half of members (preserving at least 1 member; skipped when `len(members) <= 2`).

### 2.7 Selection, Fitness & Generational Lifecycle (`neat/selection.py`, `neat/fitness.py`, `neat/population.py`)

- **Fitness Scoring (`neat/fitness.py`)**:
  `compute_fitness()` combines survival, pipe milestones, gap alignment, and boundary penalties (clamped $\ge 0$):
  - `frame_reward = 0.1` per frame survived
  - `pipe_reward = 15.0` per pipe passed
  - `center_bonus_weight = 2.0` scaled by closeness to `pipe_center` at death (`1 - |dist_to_gap| / 256.0`)
  - `boundary_penalty = 1.0` if colliding with top/bottom boundaries

- **Selection Operators (`neat/selection.py`)**:
  - `tournament_selection(species, tournament_size=3)` (used during breeding)
  - `elitism_selection(species, elite_size=1)` (preserves top performers)
  - `roulette_selection(species)` (fitness-proportionate selection)

- **Generational Evolution (`Population.next_generation()`)**:

```mermaid
sequenceDiagram
    participant Sim as Game / Evaluator
    participant Pop as Population
    participant Sp as Species
    participant Sel as Selection / Crossover / Mutation

    Sim->>Pop: next_generation()
    Pop->>Pop: evaluate_fitness() & update best_genome
    Pop->>Sp: sort_species() -> sort_members(), calculate_average_fitness()
    Pop->>Pop: remove_stale_species() (drop staleness >= max_staleness, keep best)
    Pop->>Pop: reproduce()
    Note over Pop: Keep global elites & champs of species (>= 5 members)
    Pop->>Sp: cull(survival_threshold=0.5)
    Pop->>Sel: Allocate remaining slots by average_fitness -> breed children
    Pop->>Pop: speciate() new offspring against representatives
    Pop->>Pop: generation += 1
```

---

## 3. Flappy Bird Integration & JS ↔ Brython Bridge

### 3.1 Input Normalization (`neat/utils.py` & `src/brain.py`)

Every frame during AI mode, `src/Game.js` selects the next upcoming pipe (`pipe.x + pipeWidth > bird.x - bird.width / 2`)—or falls back to `(canvas.width, canvas.height / 2)` before the first pipe spawns—and sends raw state to `window.aiBridge.decide(data, index)`.

`normalize_flappy_inputs()` maps the 4 raw inputs into bounded network inputs:

| Index | Raw State | Normalization | Range |
| :--- | :--- | :--- | :--- |
| `0` | `birdY` | `bird_y / canvas_height` | `[0.0, 1.0]` |
| `1` | `pipeCenter - birdY` | `(pipe_center - bird_y) / canvas_height` | `[-1.0, 1.0]` |
| `2` | `distToPipe` | `dist_to_pipe / canvas_width` | `[-0.5, 1.5]` |
| `3` | `velocity` | `velocity / 10.0` | `[-1.0, 1.0]` |

Plus the genome's `BIAS` node fixed at `1.0`. If the single `OUTPUT` node activation exceeds `0.5`, `Bird.triggerFlapAction()` sets `bird.velocity = -window.gameConfig.jumpPower`.

### 3.2 `window.aiBridge` Contract & Readiness Handshake

Because `src/Game.js` (ES module) and `src/brain.py` (Brython script) load independently, `Game.js` initializes safe defaults while preserving any already-attached bridge properties, and gates AI startup on readiness:

1. `index.html` initializes `#ai-start-btn` as `disabled` with text `LOADING AI...`.
2. `src/brain.py` adds `neat` to `sys.path`, instantiates `NeatRunner` (`Population(population_size=50, num_inputs=4, num_outputs=1)`), pre-builds `NeuralNetwork`s for generation 1, binds all methods onto `window.aiBridge`, sets `window.aiBridge.isReady = True`, and dispatches `CustomEvent("aiBridgeReady")` on `window`.
3. `src/Game.js` enables `#ai-start-btn` (`START TRAINING`) upon `isReady` / `aiBridgeReady`.

**Bridge Methods:**

| Property / Method | Direction | Purpose |
| :--- | :--- | :--- |
| `isAiEnabled` | JS → Python | `true` in AI Training mode, `false` in manual mode. |
| `isReady` | Python → JS | `true` once `src/brain.py` finishes binding methods. |
| `decide(data, index)` | JS → Python | Runs `feed_forward()` for bird `index`, tracks frame survival & score; returns `bool` flap action. |
| `reportDead(index, score, distToGap, hitBoundary)` | JS → Python | Marks bird `index` dead and evaluates `genome.fitness` immediately. |
| `getGen()` | JS → Python | Returns `population.generation`. |
| `getAlive()` | JS → Python | Returns count of birds still alive in current generation. |
| `getBest()` | JS → Python | Returns `round(best_fitness, 1)`. |
| `nextGen()` | JS → Python | Evaluates any remaining genomes, runs `population.next_generation()`, and rebuilds phenotypes. |
| `reset(config)` | JS → Python | Re-initializes `Population` from UI sliders (`popSize`, `mutationRate`, `maxStaleness`). |
| `updateConfig(config)` | JS → Python | Updates `mutationRate` and `maxStaleness` live without resetting the population. |

### 3.3 Module Import Compatibility (`neat/__init__.py`)

Person 1's `mutation.py` and `species.py` use bare sibling imports (`from node_gene import NodeGene`, `from crossover import crossover`). To support both execution environments without duplicating code:
- **In Brython (`src/brain.py`):** Prepends `"neat"` to `sys.path`.
- **In CPython (`neat/__init__.py`):** Automatically inserts the `neat/` package directory onto `sys.path` when imported as `import neat` or `from neat.population import Population`.
