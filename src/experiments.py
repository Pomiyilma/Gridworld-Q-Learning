import csv
import os
import numpy as np
import matplotlib.pyplot as plt

try:
    from src.environment import GridWorld
    from src.agent import QLearningAgent
    from src.train import (
        SEED,
        ALPHA,
        GAMMA,
        EPSILON,
        EPSILON_DECAY,
        MIN_EPSILON,
        NUM_EPISODES,
        MAX_STEPS,
        EVAL_EPISODES,
        set_seed,
        train_agent,
        evaluate_policy,
    )
except ImportError:
    from environment import GridWorld
    from agent import QLearningAgent
    from train import (
        SEED,
        ALPHA,
        GAMMA,
        EPSILON,
        EPSILON_DECAY,
        MIN_EPSILON,
        NUM_EPISODES,
        MAX_STEPS,
        EVAL_EPISODES,
        set_seed,
        train_agent,
        evaluate_policy,
    )


BASELINE_CONFIG = {   #default values alpha=0.1, gamma=0.99, epsilon=0.2, epsilon_decay=0.995, min_epsilon=0.01, num_episodes=2000, step_penalty=-1.
    "name": "Baseline (Default)",
    "factor": "Baseline",
    "alpha": ALPHA,
    "gamma": GAMMA,
    "epsilon": EPSILON,
    "epsilon_decay": EPSILON_DECAY,
    "min_epsilon": MIN_EPSILON,
    "num_episodes": NUM_EPISODES,
    "step_penalty": -1,
}


def build_experiments():  #define 1 factor at a time experiments starting from BASELINE_CONFIG.

    specs = [
        {},
        {"name": "Episodes = 10", "factor": "Episode count", "num_episodes": 10},
        {"name": "Episodes = 25", "factor": "Episode count", "num_episodes": 25},
        {"name": "Episodes = 50", "factor": "Episode count", "num_episodes": 50},
        {"name": "Episodes = 200", "factor": "Episode count", "num_episodes": 200},
        {"name": "Episodes = 500", "factor": "Episode count", "num_episodes": 500},
        {"name": "Alpha = 0.01", "factor": "Learning rate (alpha)", "alpha": 0.01},
        {"name": "Alpha = 0.5", "factor": "Learning rate (alpha)", "alpha": 0.5},
        {"name": "Alpha = 0.9", "factor": "Learning rate (alpha)", "alpha": 0.9},
        {"name": "Gamma = 0.0", "factor": "Discount factor (gamma)", "gamma": 0.0},
        {"name": "Gamma = 0.5", "factor": "Discount factor (gamma)", "gamma": 0.5},
        {"name": "Gamma = 0.9", "factor": "Discount factor (gamma)", "gamma": 0.9},
        {"name": "Epsilon = 0.05", "factor": "Initial epsilon", "epsilon": 0.05},
        {"name": "Epsilon = 0.8", "factor": "Initial epsilon", "epsilon": 0.8},
        {"name": "Decay = 0.95", "factor": "Epsilon decay", "epsilon_decay": 0.95},
        {"name": "Decay = 0.999", "factor": "Epsilon decay", "epsilon_decay": 0.999},
        {"name": "Train Step Penalty = 0", "factor": "Reward design", "step_penalty": 0},
    ]
    return [{**BASELINE_CONFIG, **override} for override in specs]


def run_single_experiment(cfg, seed=SEED, eval_episodes=EVAL_EPISODES, max_steps=MAX_STEPS):
    """Train one agent with cfg and evaluate it on the standard GridWorld."""
    set_seed(seed)

    train_env = GridWorld(rows=5, cols=5, max_steps=max_steps, step_penalty=cfg["step_penalty"])
    eval_env = GridWorld(rows=5, cols=5, max_steps=max_steps) 

    agent = QLearningAgent(
        actions=train_env.actions,
        alpha=cfg["alpha"],
        gamma=cfg["gamma"],
        epsilon=cfg["epsilon"],
        epsilon_decay=cfg["epsilon_decay"],
        min_epsilon=cfg["min_epsilon"],
    )

    train_stats = train_agent(
        train_env,
        agent,
        num_episodes=cfg["num_episodes"],
        max_steps=max_steps,
        log_every=0,
    )
    eval_stats = evaluate_policy(
        eval_env,
        action_selector=lambda state: agent.choose_action(state, greedy=True),
        eval_episodes=eval_episodes,
        max_steps=max_steps,
    )

    return {
        **cfg,
        **eval_stats,
        "training_success_rate": train_stats["training_success_rate"],
        "training_avg_return": float(np.mean(train_stats["training_rewards"])),
        "training_rewards": train_stats["training_rewards"],
    }


def run_random_baseline(seed=SEED, eval_episodes=EVAL_EPISODES, max_steps=MAX_STEPS):
    
    set_seed(seed)
    eval_env = GridWorld(rows=5, cols=5, max_steps=max_steps)

    eval_stats = evaluate_policy(
        eval_env,
        action_selector=lambda state: int(np.random.choice(eval_env.actions)),
        eval_episodes=eval_episodes,
        max_steps=max_steps,
    )

    return {
        "name": "Random-Action Baseline",
        "factor": "Bonus Baseline",
        "alpha": "-",
        "gamma": "-",
        "epsilon": "1.0 (fixed)",
        "epsilon_decay": "-",
        "min_epsilon": "-",
        "num_episodes": 0,
        "step_penalty": -1,
        **eval_stats,
        "training_success_rate": float("nan"),
        "training_avg_return": float("nan"),
        "training_rewards": [],
    }


def print_results_table(results):
    """Print a formatted comparison table of all experiments and the random baseline."""
    header = (
        f"{'Experiment':<24} | {'Factor':<23} | {'Train Avg':>9} | {'Eval Succ%':>10} | "
        f"{'Eval Return':>11} | {'Eval Steps':>10} | {'Successes':>9}"
    )
    print("\n" + "=" * len(header))
    print(header)
    print("-" * len(header))
    for r in results:
        train_str = f"{r['training_avg_return']:.2f}" if not np.isnan(r["training_avg_return"]) else "-"
        steps_str = f"{r['average_steps']:.1f}" if not np.isnan(r["average_steps"]) else "N/A"
        succ_str = f"{r['successful_episodes']}/{r['eval_episodes']}"
        print(
            f"{r['name']:<24} | {r['factor']:<23} | {train_str:>9} | {r['success_rate']:>9.1f}% | "
            f"{r['average_return']:>11.2f} | {steps_str:>10} | {succ_str:>9}"
        )
    print("=" * len(header))


def save_results_csv(results, results_dir):
    """Save experiment metrics to results/experiment_results.csv."""
    csv_path = os.path.join(results_dir, "experiment_results.csv")
    fields = [
        "name",
        "factor",
        "alpha",
        "gamma",
        "epsilon",
        "epsilon_decay",
        "num_episodes",
        "step_penalty",
        "training_success_rate",
        "training_avg_return",
        "success_rate",
        "average_return",
        "average_steps",
        "successful_episodes",
        "eval_episodes",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            writer.writerow({k: r[k] for k in fields})
    return csv_path


def save_comparison_plot(results, results_dir):
    """Plot key training curves alongside Q-Learning vs Random Baseline metrics."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left panel: Moving-average training returns for selected 2000-episode runs
    curve_names = {
        "Baseline (Default)",
        "Alpha = 0.01",
        "Gamma = 0.0",
        "Epsilon = 0.8",
        "Decay = 0.999",
    }
    window = 50
    for r in results:
        if r["name"] in curve_names and len(r["training_rewards"]) >= window:
            ma = np.convolve(r["training_rewards"], np.ones(window) / window, mode="valid")
            axes[0].plot(ma, label=r["name"])

    axes[0].set_title("Training Curves (50-Episode Moving Average)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Training Return")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # Right panel: Q-learning Baseline vs Random-Action Baseline
    q_base = next(r for r in results if r["name"] == "Baseline (Default)")
    rand_base = next(r for r in results if r["name"] == "Random-Action Baseline")

    labels = ["Success Rate (%)", "Avg Return", "Avg Steps to Goal"]
    q_vals = [q_base["success_rate"], q_base["average_return"], q_base["average_steps"]]
    rand_vals = [
        rand_base["success_rate"],
        rand_base["average_return"],
        0.0 if np.isnan(rand_base["average_steps"]) else rand_base["average_steps"],
    ]

    x = np.arange(len(labels))
    width = 0.35
    bars1 = axes[1].bar(x - width / 2, q_vals, width, label="Q-Learning (Baseline)")
    bars2 = axes[1].bar(x + width / 2, rand_vals, width, label="Random-Action Baseline")

    axes[1].set_title("Q-Learning vs. Random-Action Baseline (100 Eval Episodes)")
    axes[1].axhline(0, color="gray", linewidth=0.8)
    axes[1].set_ylim(-205, 118)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels)
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    for bar in list(bars1) + list(bars2):
        h = bar.get_height()
        axes[1].annotate(
            f"{h:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3 if h >= 0 else -12),
            textcoords="offset points",
            ha="center",
            va="bottom" if h >= 0 else "top",
            fontsize=8,
        )

    plt.tight_layout()
    plot_path = os.path.join(results_dir, "experiment_comparison.png")
    plt.savefig(plot_path, dpi=150)
    plt.close()
    return plot_path


if __name__ == "__main__":
    results_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
    os.makedirs(results_dir, exist_ok=True)

    print(f"Running controlled experiments (SEED={SEED}, EVAL_EPISODES={EVAL_EPISODES})...")
    all_results = [run_single_experiment(cfg) for cfg in build_experiments()]
    all_results.append(run_random_baseline())

    print_results_table(all_results)
    csv_path = save_results_csv(all_results, results_dir)
    plot_path = save_comparison_plot(all_results, results_dir)
    print(f"\nSaved CSV results to: {csv_path}")
    print(f"Saved comparison plot to: {plot_path}")
