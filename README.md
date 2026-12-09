# Tabular Q-Learning on GridWorld

This project implements a `5x5` GridWorld environment from scratch in Python and trains a **tabular Q-learning agent** to discover an optimal route from the start state to the goal state through trial-and-error interaction.

---

## Project Structure

```text
iCog-RL-Grid-World/
├── src/
│   ├── __init__.py        # Marks src as a Python package
│   ├── environment.py     # GridWorld environment (grid, rules, rewards, step/reset)
│   ├── agent.py           # QLearningAgent (Q-table, epsilon-greedy, Bellman update)
│   ├── train.py           # Training loop, greedy evaluation, route/policy display, plot
│   ├── experiments.py     # One-factor-at-a-time experiments + random-action baseline
│   └── visualize.py       # Interactive Tkinter simulator (Start/Pause/Step/Reset)
├── results/
│   ├── training_progress.png       # Raw & moving-average training returns
│   ├── experiment_comparison.png   # Hyperparameter curves & baseline bar chart
│   └── experiment_results.csv      # Full experiment metrics table
├── requirements.txt       # Python dependencies
├── README.md              # Project & algorithm documentation
└── REPORT.md              # Technical report (experiments, metrics, limitations)
```

---

## How the Implementation Works

### 1. GridWorld Environment (`src/environment.py`)
`GridWorld` simulates a deterministic `5x5` navigation task (`rows=5, cols=5`, `max_steps=100`):

- **State Definition:** Each state is a `(row, col)` tuple representing the agent's 0-indexed coordinates.
  - **Start state (`S`):** `(0, 0)` (top-left)
  - **Goal state (`G`):** `(4, 4)` (bottom-right)
  - **Obstacles (`#`):** `[(1, 1), (1, 3), (3, 1), (3, 3)]` (4 blocked cells, leaving 21 valid states)
  - Grid cell encodings: `0 = empty (.)`, `1 = obstacle (#)`, `2 = start (S)`, `3 = goal (G)`.
- **Action Definition:** Four discrete actions stored in `self.actions = [0, 1, 2, 3]`:
  - `0`: Up (`row - 1`)
  - `1`: Down (`row + 1`)
  - `2`: Left (`col - 1`)
  - `3`: Right (`col + 1`)
- **Movement & Boundary Rules (`step(action)`):**
  - Moving outside `[0, rows - 1]` or `[0, cols - 1]` keeps the agent in its current cell and applies `boundary_penalty = -1`.
  - Moving onto an obstacle bounces the agent back to its current cell and applies `obstacle_penalty = -10`.
  - Moving onto the goal `(4, 4)` grants `goal_reward = +50`.
  - Any other valid move incurs `step_penalty = -1` (encouraging the shortest possible path).
- **Episode Termination:** An episode finishes (`done = True`) when the agent reaches `self.goal` or hits `self.max_steps` (`100` steps). `step()` returns `(next_state, reward, done, info)` where `info` records `goal_reached` and `truncated`.

### 2. Q-Table Structure (`src/agent.py`)
`QLearningAgent` stores action-value estimates $Q(s, a)$ in a `defaultdict`:
```python
self.Q = defaultdict(lambda: np.zeros(len(actions)))
```
Every newly encountered `(row, col)` state is lazily initialized to `[0.0, 0.0, 0.0, 0.0]` (one estimate for `Up`, `Down`, `Left`, `Right`). Using `get_q_table()` returns a safe deep-copied regular dictionary for inspection.

### 3. Tabular Q-Learning Update Rule
After each transition $(s, a, r, s', \text{done})$, `agent.learn(...)` updates $Q(s, a)$ toward the Bellman optimality target:

$$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ \text{target} - Q(s, a) \Big]$$

where:
- If `done` is `True`: $\text{target} = r$ (no future transitions remain)
- If `done` is `False`: $\text{target} = r + \gamma \max_{a'} Q(s', a')$

Because the update uses $\max_{a'} Q(s', a')$ regardless of the exploratory move that might be picked next, Q-learning is an **off-policy** temporal-difference algorithm.

### 4. Epsilon-Greedy Action Selection & Decay
`agent.choose_action(state, greedy=False)` balances **exploration** and **exploitation**:
- **Evaluation (`greedy=True`) or with probability $1 - \varepsilon$:** selects the action(s) with maximum Q-value $\max_a Q(s, a)$, breaking ties randomly via `np.random.choice(best_actions)` so initial zero-valued ties do not bias toward action `0` (`Up`).
- **Exploration (with probability $\varepsilon$):** picks uniformly at random from `self.actions`.
- **Epsilon Decay:** At the end of every episode, `decay_epsilon()` reduces curiosity multiplicatively down to a minimum floor:
  $$\varepsilon \leftarrow \max(\varepsilon_{\min},\; \varepsilon \times \text{epsilon\_decay})$$

### 5. Training Procedure & Default Hyperparameters (`src/train.py`)
1. Lock random seeds (`SEED = 42` for `numpy.random` and Python `random`) for reproducibility.
2. Run `NUM_EPISODES = 2000` training episodes. Each episode resets the agent to `(0, 0)` and steps until `done` or `MAX_STEPS = 100`, calling `choose_action`, `env.step`, and `agent.learn` at every step, then `agent.decay_epsilon()` once per episode.
3. Default baseline hyperparameters:
   - Learning rate: `ALPHA = 0.1`
   - Discount factor: `GAMMA = 0.99`
   - Initial exploration: `EPSILON = 0.2`
   - Decay factor: `EPSILON_DECAY = 0.995`
   - Minimum exploration: `MIN_EPSILON = 0.01`
   - Training episodes: `NUM_EPISODES = 2000`
   - Max steps per episode: `MAX_STEPS = 100`
   - Evaluation episodes: `EVAL_EPISODES = 100`

### 6. Evaluation Method
Immediately after training, the agent is evaluated over `EVAL_EPISODES = 100` fresh episodes with `greedy=True` (no exploratory $\varepsilon$-random moves and no `learn()` updates). Three metrics are computed:
- **Success rate:** Percentage of evaluation episodes reaching `(4, 4)`.
- **Average episode return:** Mean cumulative reward across *all* evaluation episodes (including failures).
- **Average steps to goal:** Mean steps taken *only* in successful evaluation episodes (reported alongside the number of successful episodes).

---

## Dependencies & Setup

- Python 3.11+
- Packages listed in [requirements.txt](file:///c:/Dev/iCog-RL-Grid-World/requirements.txt) (`numpy`, `matplotlib`, and dependencies).

Create/activate the virtual environment and install dependencies:
```bash
# Git Bash (Windows)
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
```

---

## How to Run

From the repository root (`/c/Dev/iCog-RL-Grid-World`) with `(venv)` active:

1. **Train and evaluate the default Q-learning agent** (saves `results/training_progress.png`, prints metrics, policy arrows, and greedy route):
   ```bash
   python src/train.py
   ```
   *(You can also run it as a module: `python -m src.train`.)*

2. **Run all controlled hyperparameter experiments + random-action baseline** (saves `results/experiment_results.csv` and `results/experiment_comparison.png`):
   ```bash
   python src/experiments.py
   ```

3. **Launch the interactive visual simulator** (`Start`, `Pause`, `Step Once`, `Reset`, live Q-values & arrows):
   ```bash
   python src/visualize.py
   ```
