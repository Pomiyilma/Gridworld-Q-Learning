import tkinter as tk
from tkinter import ttk
import numpy as np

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
        MAX_STEPS,
        set_seed,
        train_agent,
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
        MAX_STEPS,
        set_seed,
        train_agent,
    )


ACTION_ARROWS = {0: "↑", 1: "↓", 2: "←", 3: "→"}


class GridWorldVisualizer:
    """Interactive Tkinter visualizer for training and evaluating Q-learning on GridWorld."""

    def __init__(self, root):
        self.root = root
        self.root.title("iCog-RL-Grid-World — Interactive Q-Learning Simulator")
        self.root.configure(bg="#F8FAFC")
        self.root.resizable(False, False)

        self.cell_size = 96
        self.pad = 16

        self.running = False
        self.after_id = None
        self.mode_var = tk.StringVar(value="train")
        self.speed_var = tk.IntVar(value=180)  # ms delay per step

        self._init_rl_state()
        self._build_ui()
        self._refresh_view("Ready — press Start or Step to begin.")

    def _init_rl_state(self):
        """Initialize fresh GridWorld, QLearningAgent, and episode counters."""
        set_seed(SEED)
        self.env = GridWorld(rows=5, cols=5, max_steps=MAX_STEPS)
        self.agent = QLearningAgent(
            actions=self.env.actions,
            alpha=ALPHA,
            gamma=GAMMA,
            epsilon=EPSILON,
            epsilon_decay=EPSILON_DECAY,
            min_epsilon=MIN_EPSILON,
        )
        self.episode = 1
        self.state = self.env.reset()
        self.episode_reward = 0
        self.episode_done = False
        self.trail = [self.state]
        self.last_event = "Episode initialized at S (0, 0)"

    def _build_ui(self):
        """Construct the canvas, telemetry panel, and playback controls."""
        main = tk.Frame(self.root, bg="#F8FAFC", padx=18, pady=16)
        main.pack()

        # Header
        header = tk.Label(
            main,
            text="Tabular Q-Learning on 5×5 GridWorld",
            font=("Segoe UI", 16, "bold"),
            fg="#0F172A",
            bg="#F8FAFC",
        )
        header.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        # Left: Grid Canvas
        canvas_size = self.env.cols * self.cell_size + self.pad * 2
        self.canvas = tk.Canvas(
            main,
            width=canvas_size,
            height=canvas_size,
            bg="#FFFFFF",
            highlightthickness=1,
            highlightbackground="#CBD5E1",
        )
        self.canvas.grid(row=1, column=0, padx=(0, 18), sticky="n")

        # Right: Controls & Telemetry
        panel = tk.Frame(main, bg="#FFFFFF", padx=16, pady=14, highlightthickness=1, highlightbackground="#CBD5E1")
        panel.grid(row=1, column=1, sticky="ns")

        tk.Label(panel, text="Mode", font=("Segoe UI", 11, "bold"), fg="#1E3A5F", bg="#FFFFFF").pack(anchor="w")
        ttk.Radiobutton(
            panel,
            text="Train Live (ε-greedy + learn)",
            variable=self.mode_var,
            value="train",
            command=self._on_mode_change,
        ).pack(anchor="w", pady=(4, 2))
        ttk.Radiobutton(
            panel,
            text="Evaluate (Greedy only, no learn)",
            variable=self.mode_var,
            value="eval",
            command=self._on_mode_change,
        ).pack(anchor="w", pady=(0, 10))

        # Playback buttons
        tk.Label(panel, text="Playback Controls", font=("Segoe UI", 11, "bold"), fg="#1E3A5F", bg="#FFFFFF").pack(anchor="w")
        btn_grid = tk.Frame(panel, bg="#FFFFFF")
        btn_grid.pack(fill="x", pady=(6, 10))

        btn_style = {"font": ("Segoe UI", 10, "bold"), "width": 13, "pady": 5, "bd": 0, "cursor": "hand2"}
        self.start_btn = tk.Button(btn_grid, text="▶ Start", bg="#0D9488", fg="#FFFFFF", command=self.start, **btn_style)
        self.start_btn.grid(row=0, column=0, padx=(0, 6), pady=3)

        self.pause_btn = tk.Button(btn_grid, text="⏸ Pause", bg="#D97706", fg="#FFFFFF", command=self.pause, **btn_style)
        self.pause_btn.grid(row=0, column=1, pady=3)

        self.step_btn = tk.Button(btn_grid, text="⏭ Step Once", bg="#1E3A5F", fg="#FFFFFF", command=self.step_once, **btn_style)
        self.step_btn.grid(row=1, column=0, padx=(0, 6), pady=3)

        self.reset_ep_btn = tk.Button(btn_grid, text="↺ Reset Episode", bg="#475569", fg="#FFFFFF", command=self.reset_episode, **btn_style)
        self.reset_ep_btn.grid(row=1, column=1, pady=3)

        # Quick training & full reset
        tk.Label(panel, text="Demo Shortcuts", font=("Segoe UI", 11, "bold"), fg="#1E3A5F", bg="#FFFFFF").pack(anchor="w", pady=(4, 4))
        fast_row = tk.Frame(panel, bg="#FFFFFF")
        fast_row.pack(fill="x", pady=(0, 10))

        tk.Button(
            fast_row,
            text="⚡ Fast-Train 500 Eps",
            font=("Segoe UI", 9, "bold"),
            bg="#059669",
            fg="#FFFFFF",
            bd=0,
            padx=10,
            pady=6,
            cursor="hand2",
            command=lambda: self.fast_train(500),
        ).pack(side="left", padx=(0, 6))

        tk.Button(
            fast_row,
            text="Clear Q-Table",
            font=("Segoe UI", 9, "bold"),
            bg="#DC2626",
            fg="#FFFFFF",
            bd=0,
            padx=10,
            pady=6,
            cursor="hand2",
            command=self.reset_all,
        ).pack(side="left")

        # Speed slider
        tk.Label(panel, text="Step Delay (ms) — Faster ⇄ Slower", font=("Segoe UI", 10, "bold"), fg="#1E3A5F", bg="#FFFFFF").pack(anchor="w")
        ttk.Scale(panel, from_=20, to=600, variable=self.speed_var, orient="horizontal").pack(fill="x", pady=(4, 12))

        # Telemetry readout
        tk.Label(panel, text="Live Telemetry", font=("Segoe UI", 11, "bold"), fg="#1E3A5F", bg="#FFFFFF").pack(anchor="w")
        self.telemetry_var = tk.StringVar()
        telemetry_box = tk.Label(
            panel,
            textvariable=self.telemetry_var,
            font=("Consolas", 10),
            fg="#0F172A",
            bg="#F1F5F9",
            justify="left",
            anchor="nw",
            padx=10,
            pady=10,
            width=34,
            height=9,
        )
        telemetry_box.pack(fill="both", expand=True, pady=(4, 0))

    def _on_mode_change(self):
        self.pause()
        self.reset_episode()
        mode_name = "Training (ε-greedy)" if self.mode_var.get() == "train" else "Evaluation (Greedy only)"
        self._refresh_view(f"Switched to {mode_name}")

    def start(self):
        """Start or resume animated simulation."""
        if self.running:
            return
        if self.episode_done:
            self._start_next_episode()
        self.running = True
        self._schedule_next_step()

    def pause(self):
        """Pause animated simulation."""
        self.running = False
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None
        self._refresh_view("Paused")

    def reset_episode(self):
        """Reset current episode back to Start without clearing learned Q-values."""
        self.pause()
        self.state = self.env.reset()
        self.episode_reward = 0
        self.episode_done = False
        self.trail = [self.state]
        self._refresh_view("Episode reset to S (0, 0)")

    def reset_all(self):
        """Reset both environment and agent Q-table to start fresh."""
        self.pause()
        self._init_rl_state()
        self._refresh_view("Cleared Q-table and reset to Episode 1")

    def fast_train(self, n_episodes=500):
        """Run n_episodes silently in the background to demonstrate trained behavior."""
        self.pause()
        stats = train_agent(self.env, self.agent, num_episodes=n_episodes, max_steps=MAX_STEPS, log_every=0)
        self.episode += n_episodes
        self.state = self.env.reset()
        self.episode_reward = 0
        self.episode_done = False
        self.trail = [self.state]
        self.mode_var.set("eval")
        self._refresh_view(
            f"Fast-trained {n_episodes} eps (train succ: {stats['training_success_rate']:.0f}%). Ready in Greedy Eval!"
        )

    def step_once(self):
        """Execute a single environment step (and learn if in Train mode)."""
        self.pause()
        if self.episode_done:
            self._start_next_episode()
            self._refresh_view("Started next episode")
            return
        self._advance_one_step()

    def _schedule_next_step(self):
        if not self.running:
            return
        delay = max(20, int(self.speed_var.get()))
        self.after_id = self.root.after(delay, self._tick)

    def _tick(self):
        if not self.running:
            return
        if self.episode_done:
            self._start_next_episode()
        else:
            self._advance_one_step()
        self._schedule_next_step()

    def _start_next_episode(self):
        if self.mode_var.get() == "train":
            self.episode += 1
        self.state = self.env.reset()
        self.episode_reward = 0
        self.episode_done = False
        self.trail = [self.state]

    def _advance_one_step(self):
        is_greedy = self.mode_var.get() == "eval"
        action = self.agent.choose_action(self.state, greedy=is_greedy)
        next_state, reward, done, info = self.env.step(action)

        if not is_greedy:
            self.agent.learn(self.state, action, reward, next_state, done)

        self.episode_reward += reward
        self.state = next_state
        self.trail.append(next_state)
        self.episode_done = done

        action_name = self.env.action_names[action]
        status = f"{action_name} → {next_state} (reward {reward:+d})"

        if done:
            if not is_greedy:
                self.agent.decay_epsilon()
            if info.get("goal_reached"):
                status = f"Reached Goal G in {self.env.steps} steps! (Return {self.episode_reward:+d})"
            else:
                status = f"Timed out at {self.env.steps} steps (Return {self.episode_reward:+d})"
            if is_greedy:
                # Pause cleanly at Goal in Evaluate mode so user can inspect the finished route
                self.running = False
                if self.after_id is not None:
                    self.root.after_cancel(self.after_id)
                    self.after_id = None

        self._refresh_view(status)

    def _tile_fill_color(self, pos):
        """Return tile background color, shading visited tiles lightly by max Q-value."""
        if pos in self.env.obstacles:
            return "#0F172A"
        if pos == self.env.goal:
            return "#059669"
        if pos == self.env.start:
            return "#CCFBF1"
        if pos in self.agent.Q:
            max_q = float(np.max(self.agent.Q[pos]))
            if max_q > 0:
                intensity = min(1.0, max_q / 50.0)
                r = int(248 - intensity * 55)
                g = int(250 - intensity * 8)
                b = int(252 - intensity * 35)
                return f"#{r:02x}{g:02x}{b:02x}"
        return "#F8FAFC"

    def _refresh_view(self, status_msg):
        """Redraw the 5x5 GridWorld canvas and telemetry text."""
        self.last_event = status_msg
        self.canvas.delete("all")

        for r in range(self.env.rows):
            for c in range(self.env.cols):
                pos = (r, c)
                x0 = self.pad + c * self.cell_size
                y0 = self.pad + r * self.cell_size
                x1 = x0 + self.cell_size
                y1 = y0 + self.cell_size

                fill = self._tile_fill_color(pos)
                outline = "#0D9488" if pos in self.trail and pos not in self.env.obstacles else "#CBD5E1"
                width = 2 if pos in self.trail else 1
                self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline=outline, width=width)

                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                if pos in self.env.obstacles:
                    self.canvas.create_text(cx, cy, text="#", font=("Consolas", 20, "bold"), fill="#F8FAFC")
                elif pos == self.env.goal:
                    self.canvas.create_text(cx, cy - 10, text="G", font=("Segoe UI", 18, "bold"), fill="#FFFFFF")
                    self.canvas.create_text(cx, cy + 16, text="+50", font=("Consolas", 10, "bold"), fill="#D1FAE5")
                else:
                    if pos == self.env.start:
                        self.canvas.create_text(x0 + 14, y0 + 13, text="S", font=("Segoe UI", 10, "bold"), fill="#0D9488")
                    if pos in self.agent.Q:
                        q_vals = self.agent.Q[pos]
                        best_a = int(np.argmax(q_vals))
                        max_q = float(np.max(q_vals))
                        self.canvas.create_text(cx, cy - 6, text=ACTION_ARROWS[best_a], font=("Segoe UI", 18, "bold"), fill="#1E3A5F")
                        self.canvas.create_text(cx, y1 - 14, text=f"Q:{max_q:.1f}", font=("Consolas", 8), fill="#475569")

        # Draw agent marker on top of current cell
        ar, ac = self.state
        ax = self.pad + ac * self.cell_size + self.cell_size / 2
        ay = self.pad + ar * self.cell_size + self.cell_size / 2
        rad = 18
        self.canvas.create_oval(ax - rad, ay - rad, ax + rad, ay + rad, fill="#0D9488", outline="#0F172A", width=2)
        self.canvas.create_text(ax, ay, text="A", font=("Segoe UI", 13, "bold"), fill="#FFFFFF")

        mode_label = "Train (ε-greedy)" if self.mode_var.get() == "train" else "Evaluate (Greedy)"
        eps_display = f"{self.agent.epsilon:.3f}" if self.mode_var.get() == "train" else "0.000 (off)"
        state_label = "Running" if self.running else ("Done" if self.episode_done else "Paused/Ready")

        self.telemetry_var.set(
            f"Status:       {state_label}\n"
            f"Mode:         {mode_label}\n"
            f"Episode:      {self.episode}\n"
            f"Step:         {self.env.steps} / {self.env.max_steps}\n"
            f"Ep. Return:   {self.episode_reward:+d}\n"
            f"Epsilon (ε):  {eps_display}\n"
            f"Known States: {len(self.agent.Q)} / 21\n\n"
            f"Event:\n{self.last_event}"
        )


def main():
    root = tk.Tk()
    GridWorldVisualizer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
