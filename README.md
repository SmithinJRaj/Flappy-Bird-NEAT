# Flappy Bird + NEAT (FlappyWeb)

An interactive Flappy Bird clone built with **HTML5 Canvas + vanilla JavaScript (ES modules)** and a **Python NEAT (NeuroEvolution of Augmenting Topologies)** engine running in the browser via **Brython**.

You can play manually or switch to **AI Training** mode to watch a population of neural-network-controlled birds evolve across generations to navigate pipes, while tuning both game physics and evolutionary hyperparameters in real time.

---

## Features

- **Manual Play & AI Training Modes** via a retro main menu (`Play Game` / `AI Training`).
- **Live Game Physics Controls** (`#physics-section`):
  - **Speed** (`1x`–`5x`), **Gap** (`80`–`200` px), **Freq** (`100`–`300` frames), **Gravity** (`0.05`–`0.3`), **Jump** (`2`–`6`), and **Hitbox** debug overlay toggle.
- **NEAT Evolution Controls & Telemetry** (`#ai-section`):
  - Live **Gen**, **Alive**, and **Best** fitness display.
  - **Start / Stop Training** buttons with Brython readiness gating (`LOADING AI...` → `START TRAINING`) and automatic input locking during active training.
  - Tunable **Pop** (`10`–`200`), **Mutate** (`0.01`–`0.5`), and **Stag** (`5`–`50`) sliders.
- **Complete Python NEAT Engine (`neat/`)**:
  - Innovation tracking, weight/structural mutations, crossover with historical markings, compatibility speciation, fitness sharing, elitism, and feed-forward topological neural network execution.

---

## Project Structure

```text
flappy_bird/
├── index.html               # Menu, game canvas, config sidebar, Brython bootstrap
├── ARCHITECTURE.md          # Detailed NEAT & bridge architecture documentation
├── README.md
├── .gitignore
├── assets/
│   ├── images/              # Background, bird sprite, pipe sprites, favicon
│   └── sounds/              # Audio assets (crash, flap, score)
├── style/
│   └── main.css             # Retro UI styling, split layout, locked-input states
├── src/
│   ├── Game.js              # Game loop, state machine, UI listeners, window.aiBridge stub
│   ├── Bird.js              # Bird physics, gravity/jump config, rotation, sprite rendering
│   ├── Pipes.js             # Pipe spawning, movement, clipped rendering, score tracking
│   ├── utils.js             # AABB collision detection (isColliding)
│   └── brain.py             # Brython NeatRunner connecting JS window.aiBridge to neat/
├── neat/
│   ├── __init__.py          # Package path setup for sibling imports
│   ├── node_gene.py         # NodeGene (INPUT, HIDDEN, OUTPUT, BIAS, layer)
│   ├── connection_gene.py   # ConnectionGene (weights, innovation, enable/disable)
│   ├── innovation.py        # Global InnovationTracker for historical markings
│   ├── mutation.py          # Weight, add-connection, and add-node mutations
│   ├── crossover.py         # Innovation-aligned genome crossover
│   ├── genome.py            # Genome representation, distance, mutation/network facade
│   ├── neural_network.py    # Topological sort & feed-forward NeuralNetwork phenotype
│   ├── species.py           # Species clustering, culling, staleness, child breeding
│   ├── selection.py         # Roulette, tournament, and elitism selection
│   ├── fitness.py           # FitnessConfig & Flappy Bird fitness scoring
│   ├── population.py        # Population generational lifecycle orchestrator
│   └── utils.py             # Activations, input normalization, ID & dict serialization
└── tests/
    └── test_neat.py         # Unit & integration tests for neat/ and src/brain.py
```

---

## Quick Start (Run in Browser)

Because `index.html` loads ES modules (`src/Game.js`) and Brython fetches Python modules (`src/brain.py` and `neat/*.py`) via HTTP, **serve the repository over a local web server** rather than opening `index.html` directly with `file://`:

```bash
python3 -m http.server 8000
```

Then open [http://localhost:8000](http://localhost:8000) in your browser.

> **Note:** `index.html` loads Brython `3.12.0` (`brython.min.js` and `brython_stdlib.min.js`) from `cdnjs.cloudflare.com` and the `Press Start 2P` font from Google Fonts, so an internet connection is required when running in the browser.

### Controls

- **Manual Mode:** Press `Space` (or tap the canvas) to start, flap, and restart after Game Over. High scores persist in `localStorage` (`flappyHighScore`).
- **AI Training Mode:** Wait for `LOADING AI...` to switch to `START TRAINING`, adjust physics or NEAT sliders if desired, then click **START TRAINING**. Click **STOP** to unlock sliders and reset to ready state.

---

## Verification & Tests

Run the Python unit and integration test suite (requires Python 3):

```bash
python3 -m unittest discover -s tests -v
```

Check JavaScript module syntax (requires Node.js):

```bash
node --check src/Game.js src/Bird.js src/Pipes.js src/utils.js
```

For a complete breakdown of the NEAT algorithm, data structures, speciation math, and the JS ↔ Brython bridge contract, see [ARCHITECTURE.md](file:///home/lesmithbro/Documents/flappy_bird/ARCHITECTURE.md).
