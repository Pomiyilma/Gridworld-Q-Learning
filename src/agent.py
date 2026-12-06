import numpy as np
from collections import defaultdict

class QLearningAgent:
    """
    Tabular Q-learning agent using epsilon-greedy action selection.
    """

    def __init__(self, actions, alpha=0.1, gamma=0.99, epsilon=0.1,
                 epsilon_decay=0.995, min_epsilon=0.01):
        """
        actions      : list of possible actions (e.g. [0, 1, 2, 3])
        alpha        : learning rate (how fast we learn)
        gamma        : discount factor (how much we care about future rewards)
        epsilon      : exploration rate (probability of random action)
        epsilon_decay: how fast epsilon decreases after each episode
        min_epsilon  : lowest value epsilon is allowed to reach
        """
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        # Q-table: dictionary of dictionaries
        # Q[state][action] = value
        # We use defaultdict so that new states start with all zeros
        self.Q = defaultdict(lambda: np.zeros(len(actions)))

    def choose_action(self, state, greedy=False):
        """
        Choose an action using epsilon-greedy policy.
        If greedy=True → always take the best action (used during evaluation)
        """
        if greedy or np.random.random() > self.epsilon:
            # Exploitation: choose the action with highest Q-value
            # If there are ties, break them randomly
            q_values = self.Q[state]
            max_q = np.max(q_values)
            best_actions = np.where(q_values == max_q)[0]
            return np.random.choice(best_actions)
        else:
            # Exploration: choose a completely random action
            return np.random.choice(self.actions)

    def learn(self, state, action, reward, next_state, done):
        """
        Perform one Q-learning update.
        This is the heart of the algorithm (Equation 6.6 from Sutton & Barto).
        """
        current_q = self.Q[state][action]

        if done:
            # If the episode is finished, there is no future value
            target = reward
        else:
            # Bellman target: reward + discounted best future value
            target = reward + self.gamma * np.max(self.Q[next_state])

        # Q-learning update rule
        self.Q[state][action] = current_q + self.alpha * (target - current_q)

    def decay_epsilon(self):
        """Reduce exploration rate after each episode."""
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)

    def get_q_table(self):
        """Return a normal dictionary version of the Q-table (for inspection)."""
        return {state: q_values.copy() for state, q_values in self.Q.items()}
        