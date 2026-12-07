# Technical Report: Tabular Q-Learning in GridWorld

## 1. Implementation Summary
We implemented a deterministic `5x5` `GridWorld` environment (`src/environment.py`) and a tabular Q-learning agent (`src/agent.py`) to learn an optimal navigation policy from `S = (0, 0)` to `G = (4, 4)` around four fixed obstacles `[(1, 1), (1, 3), (3, 1), (3, 3)]`.

- **Rewards:** `-1` per normal step, `-1` for hitting grid boundaries (staying in place), `-10` for colliding with an obstacle (bouncing back), and `+50` upon reaching `G`. Because the shortest obstacle-free Manhattan path from `(0, 0)` to `(4, 4)` takes `8` steps (`7` normal moves + `1` goal move), the theoretical maximum return is:
  $$7 \times (-1) + 50 = +43$$
- **Q-Learning Update:** At each step $(s, a, r, s', \text{done})$, the agent updates:
  $$Q(s, a) \leftarrow Q(s, a) + \alpha \Big[ r + (1 - \text{done}) \gamma \max_{a'} Q(s', a') - Q(s, a) \Big]$$
- **Baseline Hyperparameters:** `SEED = 42`, $\alpha = 0.1$, $\gamma = 0.99$, $\varepsilon_0 = 0.2$, $\text{decay} = 0.995$, $\varepsilon_{\min} = 0.01$, `NUM_EPISODES = 2000`, `MAX_STEPS = 100`, `EVAL_EPISODES = 100`.

---

## 2. Experimental Method
To isolate the effect of each design choice, `src/experiments.py` uses a **one-factor-at-a-time** protocol starting from the baseline configuration (`SEED = 42`). Every trained agent—and the **Bonus Random-Action Baseline**—is evaluated under identical conditions (`GridWorld(5, 5, max_steps=100)`, `EVAL_EPISODES = 100`, `greedy=True` for Q-learning, no learning updates during evaluation).

---

## 3. Results Table & Visualizations

### 3.1 Controlled Experiments & Random-Action Baseline
*(Exact results recorded in `results/experiment_results.csv`.)*

| Experiment | Varied Factor | Train Avg Return | Eval Success Rate | Eval Avg Return | Eval Avg Steps (Goal) | Successful Episodes |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Baseline (Default)** | Baseline | 41.98 | **100.0%** | **43.00** | **8.0** | 100/100 |
| Episodes = 10 | Episode count | -24.30 | 0.0% | -100.00 | N/A | 0/100 |
| Episodes = 25 | Episode count | 6.04 | 0.0% | -100.00 | N/A | 0/100 |
| Episodes = 50 | Episode count | 21.86 | 100.0% | 43.00 | 8.0 | 100/100 |
| Episodes = 200 | Episode count | 35.63 | 100.0% | 43.00 | 8.0 | 100/100 |
| Episodes = 500 | Episode count | 39.48 | 100.0% | 43.00 | 8.0 | 100/100 |
| Alpha = 0.01 | Learning rate ($\alpha$) | 40.27 | 100.0% | 43.00 | 8.0 | 100/100 |
| Alpha = 0.5 | Learning rate ($\alpha$) | 42.30 | 100.0% | 43.00 | 8.0 | 100/100 |
| Alpha = 0.9 | Learning rate ($\alpha$) | 42.36 | 100.0% | 43.00 | 8.0 | 100/100 |
| Gamma = 0.0 | Discount factor ($\gamma$) | -21.60 | 81.0% | -16.54 | 48.0 | 81/100 |
| Gamma = 0.5 | Discount factor ($\gamma$) | 41.81 | 100.0% | 43.00 | 8.0 | 100/100 |
| Gamma = 0.9 | Discount factor ($\gamma$) | 41.98 | 100.0% | 43.00 | 8.0 | 100/100 |
| Epsilon = 0.05 | Initial $\varepsilon$ | 42.37 | 100.0% | 43.00 | 8.0 | 100/100 |
| Epsilon = 0.8 | Initial $\varepsilon$ | 38.91 | 100.0% | 43.00 | 8.0 | 100/100 |
| Decay = 0.95 | $\varepsilon$ decay | 42.34 | 100.0% | 43.00 | 8.0 | 100/100 |
| Decay = 0.999 | $\varepsilon$ decay | 40.39 | 100.0% | 43.00 | 8.0 | 100/100 |
| Train Step Penalty = 0 | Reward design | 49.29 | 100.0% | 43.00 | 8.0 | 100/100 |
| **Random-Action Baseline** | **Bonus Baseline** | — | **54.0%** | **-173.22** | **53.3** | **54/100** |

### 3.2 Plots
- **Baseline Learning Curve:** `results/training_progress.png` (raw episode returns + 50-episode moving average)
- **Experiment & Baseline Comparison:** `results/experiment_comparison.png`

### 3.3 Learned Policy & Optimal Route (Baseline Run)
Printed policy arrows (`#` = obstacle, `G` = goal):
```text
 →  →  ↓  →  ↓
 ↑  #  ↓  #  ↓
 →  →  →  →  ↓
 ↑  #  ↑  #  ↓
 →  →  →  →  G
```

Traced greedy route (`8` steps, return = `+43`):
```text
(0, 0) -> (0, 1) -> (0, 2) -> (1, 2) -> (2, 2) -> (2, 3) -> (2, 4) -> (3, 4) -> (4, 4)
 S  *  *  .  .
 .  #  *  #  .
 .  .  *  *  *
 .  #  .  #  *
 .  .  .  .  G
```

---

## 4. What the Results Show

1. **Sample Efficiency & Convergence (`Episodes`):** At `10` and `25` episodes, the agent has not yet propagated the `+50` goal signal all the way back to `(0, 0)`—so its greedy policy loops or stalls and achieves `0.0%` success (`-100.00` return). By `50` episodes, Q-values reach `(0, 0)` cleanly and greedy evaluation hits the optimal `100.0%` success / `43.00` return / `8.0` steps. Beyond `500` episodes, the policy has converged; only residual training exploration (`min_epsilon = 0.01`) keeps average training return at `~42.8` vs. `43.00` during pure greedy evaluation.
2. **Role of Discount Factor ($\gamma$):** With $\gamma = 0.0$, the agent ignores future rewards completely and can only "see" `+50` from tiles directly adjacent to `(4, 4)`. Away from the goal, all moves look like `-1` or `-10`, dropping evaluation performance to `81.0%` success, `-16.54` average return, and `48.0` steps. Raising $\gamma \ge 0.5$ enables multi-step credit assignment and restores the `8.0`-step optimal route.
3. **Learning Rate ($\alpha$) in Deterministic Worlds:** Higher $\alpha$ (`0.5`, `0.9`) increases training average return (`42.30`, `42.36` vs. `40.27` at $\alpha = 0.01$) because transitions and rewards are deterministic, so aggressive updates propagate value faster without noise-induced instability.
4. **Exploration Cost vs. Final Policy ($\varepsilon$, `decay`):** Higher initial exploration ($\varepsilon = 0.8$) or slower decay (`0.999`) lowers average *training* return (`38.91`, `40.39`) due to extra exploratory detours and obstacle hits, while still converging to the same optimal greedy policy.
5. **Reward Shaping + Discounting (`Train Step Penalty = 0`):** Even without a per-step `-1` penalty during training, $\gamma = 0.99 < 1$ still discounts delayed goal rewards ($0.99^8 \times 50 > 0.99^{10} \times 50$), guiding the agent to the `8.0`-step shortest route (`43.00` return under standard evaluation).
6. **Bonus — Q-Learning vs. Random-Action Baseline:** Under the exact same 100-episode evaluation, random action selection reaches the goal only **54.0%** of the time, averages **53.3 steps** when it succeeds, and scores **-173.22** average return due to repeated wandering and `-10` obstacle collisions. Tabular Q-learning improves success rate by **+46.0 percentage points**, raises average return by **+216.22**, and reduces path length by **85%** (`53.3` $\to$ `8.0` steps).

---

## 5. Limitations & Possible Improvements

### Limitations
1. **Tabular State-Space Scaling:** Storing a separate row in `self.Q` for every `(row, col)` works for 21 states, but fails as state spaces grow (e.g., `1000x1000` grids, continuous coordinates, or pixel observations) due to memory limits and inability to generalize between similar states.
2. **Static, Deterministic Assumption:** The learned Q-table is tied to one fixed obstacle layout and deterministic transitions. Moving a single wall or introducing stochastic wind requires retraining or re-converging, and a high learning rate ($\alpha = 0.9$) would oscillate under noisy rewards.
3. **Timeouts Treated as Terminal States (`done`):** Both goal completion and reaching `max_steps` set `done = True`, causing `learn()` to bootstrap `0` future value on timeouts rather than distinguishing true termination from episode truncation.
4. **Unvisited State Coverage:** With $\varepsilon = 0.2$ and fast decay, once an optimal corridor is found (e.g., upper-right path), off-route tiles such as `(1, 0)` and `(3, 0)` remain under-explored and show sub-optimal tie-break arrows (`↑`).

### Possible Improvements
1. **Function Approximation (DQN / Linear FA):** Replace the tabular `Q` dictionary with a linear feature approximator or neural network (Deep Q-Network) to scale to larger grids and unseen layouts.
2. **Separate `terminated` vs. `truncated` Updates:** Use `info["goal_reached"]` (already exposed by `GridWorld.step`) so timeouts still bootstrap $\gamma \max_{a'} Q(s', a')$.
3. **Multi-Seed Evaluation & Learning Rate Decay:** Average experiments across multiple random seeds (e.g., `seeds = [0, 1, 42, 100]`) and add stochastic transition probabilities ("slippery tiles") to test robustness and demonstrate why $\alpha$ decay is needed under noise.
4. **Model-Based Planning (Dyna-Q):** Reuse stored transitions to perform simulated Q-updates between real steps, cutting required environment episodes even further.
