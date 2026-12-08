import os
import random
import numpy as np
import matplotlib.pyplot as plt

try:
    from src.environment import GridWorld
    from src.agent import QLearningAgent
except ImportError:
    from environment import GridWorld
    from agent import QLearningAgent

SEED = 42   # locking for reproducibility purposes
ALPHA = 0.1
GAMMA = 0.99
EPSILON = 0.2
EPSILON_DECAY = 0.995
MIN_EPSILON = 0.01
NUM_EPISODES = 2000
MAX_STEPS = 100
EVAL_EPISODES = 100


def set_seed(seed=SEED):
    """Lock NumPy and Python random generators for reproducible runs."""
    np.random.seed(seed)
    random.seed(seed)


def train_agent(env, agent, num_episodes=NUM_EPISODES, max_steps=MAX_STEPS, log_every=200):
    """Train a Q-learning agent inside env using epsilon-greedy exploration."""
    training_rewards = []
    training_steps = []
    success_count = 0

    for episode in range(1, num_episodes + 1):
        state = env.reset()   # starting from the beginning always
        total_reward = 0
        done = False
        steps = 0

        while not done and steps < max_steps:
            action = agent.choose_action(state)          # epsilon-greedy
            next_state, reward, done, _ = env.step(action)
            agent.learn(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            steps += 1

        agent.decay_epsilon()

        training_rewards.append(total_reward)
        training_steps.append(steps)

        if state == env.goal:
            success_count += 1   # METRICS 1 (training)

        if log_every and episode % log_every == 0:
            avg_reward = np.mean(training_rewards[-log_every:])  # grab the last log_every scores then average them
            print(f"Episode {episode}/{num_episodes} | "
                  f"Avg Reward (last {log_every}): {avg_reward:.1f} | "
                  f"Epsilon: {agent.epsilon:.3f}")

    return {
        "training_rewards": training_rewards,
        "training_steps": training_steps,
        "training_success_rate": success_count / num_episodes * 100,
    }


def evaluate_policy(env, action_selector, eval_episodes=EVAL_EPISODES, max_steps=MAX_STEPS):
    """Evaluate a fixed action-selection function without learning or exploration."""
    eval_successes = 0
    eval_returns = []
    eval_steps_success = []

    for _ in range(eval_episodes):
        state = env.reset()
        total_reward = 0
        done = False
        steps = 0

        while not done and steps < max_steps:
            action = action_selector(state)
            next_state, reward, done, _ = env.step(action)

            state = next_state
            total_reward += reward
            steps += 1

        eval_returns.append(total_reward)

        if state == env.goal:
            eval_successes += 1
            eval_steps_success.append(steps)

    return {
        "success_rate": eval_successes / eval_episodes * 100,
        "average_return": float(np.mean(eval_returns)),
        "average_steps": float(np.mean(eval_steps_success)) if eval_steps_success else float("nan"),
        "successful_episodes": eval_successes,
        "eval_episodes": eval_episodes,
    }


def trace_greedy_route(env, agent, max_steps=MAX_STEPS):
    """Trace one deterministic greedy trajectory from start to goal (or loop/timeout)."""
    state = env.reset()
    route = [state]
    total_reward = 0
    visited_in_route = {state}

    for _ in range(max_steps):
        if state in agent.Q:
            q_values = agent.Q[state]
            best_action = int(np.argmax(q_values))
        else:
            best_action = 0

        next_state, reward, done, _ = env.step(best_action)
        total_reward += reward
        route.append(next_state)
        state = next_state

        if done:
            break
        if state in visited_in_route:
            # Stop early if the greedy policy enters a cycle
            break
        visited_in_route.add(state)

    return route, total_reward, state == env.goal


def print_learned_policy_and_route(env, agent, max_steps=MAX_STEPS):
    """Print the Q-table policy arrows (without mutating Q) and the greedy route."""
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
            elif state not in agent.Q:
                row_str += " · "
            else:
                best_action = int(np.argmax(agent.Q[state]))
                row_str += f" {action_arrows[best_action]} "
        print(row_str)

    route, route_return, reached_goal = trace_greedy_route(env, agent, max_steps=max_steps)
    route_str = " -> ".join(str(pos) for pos in route)
    status = "Reached Goal" if reached_goal else "Did Not Reach Goal"
    print(f"\nLearned Route ({status}, {len(route) - 1} steps, return={route_return}):")
    print(route_str)

    route_cells = set(route)
    for r in range(env.rows):
        row_str = ""
        for c in range(env.cols):
            pos = (r, c)
            if pos == env.start:
                row_str += " S "
            elif pos == env.goal:
                row_str += " G "
            elif pos in env.obstacles:
                row_str += " # "
            elif pos in route_cells:
                row_str += " * "
            else:
                row_str += " . "
        print(row_str)


def save_training_plot(training_rewards, filename="training_progress.png"):
    """Save raw and moving-average episode returns to results/<filename>."""
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(training_rewards)
    plt.title("Training Episode Returns")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")

    plt.subplot(1, 2, 2)
    window = 50  # moving average for clearer view
    if len(training_rewards) >= window:
        moving_avg = np.convolve(training_rewards, np.ones(window) / window, mode="valid")
        plt.plot(moving_avg)
    else:
        plt.plot(training_rewards)
    plt.title(f"Training Returns (Moving Average {window})")
    plt.xlabel("Episode")
    plt.ylabel("Total Reward")

    plt.tight_layout()
    plot_path = os.path.join(results_dir, filename)
    plt.savefig(plot_path, dpi=150)
    plt.close()
    return plot_path


if __name__ == "__main__":
    set_seed(SEED)

    # CREATING ENVIRONMENT AND AGENT
    env = GridWorld(rows=5, cols=5, max_steps=MAX_STEPS)
    agent = QLearningAgent(
        actions=env.actions,
        alpha=ALPHA,
        gamma=GAMMA,
        epsilon=EPSILON,
        epsilon_decay=EPSILON_DECAY,
        min_epsilon=MIN_EPSILON,
    )

    # TRAINING LOOP
    print("Starting training...")
    train_stats = train_agent(env, agent, num_episodes=NUM_EPISODES, max_steps=MAX_STEPS, log_every=200)
    print("\nTraining finished!")
    print(f"Training success rate: {train_stats['training_success_rate']:.1f}%")

    # EVALUATION (WITH PURE GREED)
    print("\nEvaluating learned policy (greedy only)...")
    eval_stats = evaluate_policy(
        env,
        action_selector=lambda state: agent.choose_action(state, greedy=True),
        eval_episodes=EVAL_EPISODES,
        max_steps=MAX_STEPS,
    )

    print("\n========== EVALUATION RESULTS ==========")
    print(f"Success rate:          {eval_stats['success_rate']:.1f}%")
    print(f"Average episode return: {eval_stats['average_return']:.2f}")
    print(f"Average steps to goal:  {eval_stats['average_steps']:.1f}  (over {eval_stats['successful_episodes']} successful episodes)")
    print("========================================")

    # SAVING PLOTS
    save_training_plot(train_stats["training_rewards"], filename="training_progress.png")
    print("\nPlot saved to results/training_progress.png")

    # TO SHOW THE LEARNED POLICY AND ROUTE
    print_learned_policy_and_route(env, agent, max_steps=MAX_STEPS)
