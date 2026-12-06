import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
import random
import os

from environment import GridWorld
from agent import QLearningAgent

# ==========================================
# 1. Reproducibility
# ==========================================
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# ==========================================
# 2. Hyperparameters (you will experiment with these)
# ==========================================
ALPHA = 0.1              # learning rate
GAMMA = 0.99             # discount factor
EPSILON = 0.2            # starting exploration rate
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.01
NUM_EPISODES = 2000      # how many times the agent tries to reach the goal
MAX_STEPS = 100
EVAL_EPISODES = 100      # how many times we test the final policy

# ==========================================
# 3. Create environment and agent
# ==========================================
env = GridWorld(rows=5, cols=5)
agent = QLearningAgent(
    actions=env.actions,
    alpha=ALPHA,
    gamma=GAMMA,
    epsilon=EPSILON,
    epsilon_decay=EPSILON_DECAY,
    min_epsilon=MIN_EPSILON
)

# ==========================================
# 4. Training Loop
# ==========================================
print("Starting training...")
training_rewards = []
training_steps = []
success_count = 0

for episode in range(1, NUM_EPISODES + 1):
    state = env.reset()
    total_reward = 0
    done = False
    steps = 0

    while not done and steps < MAX_STEPS:
        action = agent.choose_action(state)          # ε-greedy
        next_state, reward, done, _ = env.step(action)
        agent.learn(state, action, reward, next_state, done)

        state = next_state
        total_reward += reward
        steps += 1

    agent.decay_epsilon()

    training_rewards.append(total_reward)
    training_steps.append(steps)

    if state == env.goal:
        success_count += 1

    # Print progress every 200 episodes
    if episode % 200 == 0:
        avg_reward = np.mean(training_rewards[-200:])
        print(f"Episode {episode}/{NUM_EPISODES} | "
              f"Avg Reward (last 200): {avg_reward:.1f} | "
              f"Epsilon: {agent.epsilon:.3f}")

print("\nTraining finished!")
print(f"Training success rate: {success_count / NUM_EPISODES * 100:.1f}%")

# ==========================================
# 5. Evaluation (Pure Greedy Policy)
# ==========================================
print("\nEvaluating learned policy (greedy only)...")

eval_successes = 0
eval_returns = []
eval_steps_success = []

for ep in range(EVAL_EPISODES):
    state = env.reset()
    total_reward = 0
    done = False
    steps = 0

    while not done and steps < MAX_STEPS:
        action = agent.choose_action(state, greedy=True)   # NO exploration
        next_state, reward, done, _ = env.step(action)

        state = next_state
        total_reward += reward
        steps += 1

    eval_returns.append(total_reward)

    if state == env.goal:
        eval_successes += 1
        eval_steps_success.append(steps)

# ==========================================
# 6. Calculate the three required metrics
# ==========================================
success_rate = eval_successes / EVAL_EPISODES * 100
average_return = np.mean(eval_returns)
average_steps = np.mean(eval_steps_success) if eval_steps_success else float('nan')

print("\n========== EVALUATION RESULTS ==========")
print(f"Success rate:          {success_rate:.1f}%")
print(f"Average episode return: {average_return:.2f}")
print(f"Average steps to goal:  {average_steps:.1f}  (over {len(eval_steps_success)} successful episodes)")
print("========================================")

# ==========================================
# 7. Save results and create a simple plot
# ==========================================
results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(results_dir, exist_ok=True)

# Plot training progress
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(training_rewards)
plt.title("Training Episode Returns")
plt.xlabel("Episode")
plt.ylabel("Total Reward")

plt.subplot(1, 2, 2)
# Moving average for clearer view
window = 50
moving_avg = np.convolve(training_rewards, np.ones(window)/window, mode='valid')
plt.plot(moving_avg)
plt.title(f"Training Returns (Moving Average {window})")
plt.xlabel("Episode")
plt.ylabel("Total Reward")

plt.tight_layout()
plot_path = os.path.join(results_dir, "training_progress.png")
plt.savefig(plot_path, dpi=150)
print("\nPlot saved to results/training_progress.png")

# ==========================================
# 8. Show the learned policy (optional but very useful)
# ==========================================
print("\nLearned Policy (best action in each state):")
action_arrows = {0: "↑", 1: "↓", 2: "←", 3: "→"}

for r in range(env.rows):
    row_str = ""
    for c in range(env.cols):
        state = (r, c)
        if state in env.obstacles:
            row_str += " # "
        elif state == env.goal:
            row_str += " G "
        else:
            best_action = np.argmax(agent.Q[state])
            row_str += f" {action_arrows[best_action]} "
    print(row_str)
    