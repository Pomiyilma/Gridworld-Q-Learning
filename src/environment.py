import numpy as np

class GridWorld:
    """
    A simple GridWorld environment for tabular Q-learning.
    The agent starts at S and must reach G while avoiding obstacles.
    """

    def __init__(self, rows=5, cols=5):
        self.rows = rows
        self.cols = cols

        # Define the grid layout
        # 0 = empty, 1 = obstacle, 2 = start, 3 = goal
        self.grid = np.zeros((rows, cols), dtype=int)

        # Place start, goal and obstacles
        self.start = (0, 0)          # top-left
        self.goal = (rows-1, cols-1) # bottom-right
        self.obstacles = [(1, 1), (1, 3), (3, 1), (3, 3)]

        self.grid[self.start] = 2
        self.grid[self.goal] = 3
        for obs in self.obstacles:
            self.grid[obs] = 1

        # Actions: 0=Up, 1=Down, 2=Left, 3=Right
        self.actions = [0, 1, 2, 3]
        self.action_names = {
            0: "Up",
            1: "Down",
            2: "Left",
            3: "Right"
        }

        # Rewards (very important design choice)
        self.step_penalty = -1       # every normal step
        self.obstacle_penalty = -10  # hitting an obstacle
        self.goal_reward = 50        # reaching the goal
        self.boundary_penalty = -1   # trying to leave the grid

        # Episode control
        self.max_steps = 100         # prevent infinite loops
        self.current_pos = None
        self.steps = 0

    def reset(self):
        """Start a new episode. Returns the starting state."""
        self.current_pos = self.start
        self.steps = 0
        return self.current_pos

    def step(self, action):
        """
        Take one action and return:
        next_state, reward, done, info
        """
        self.steps += 1
        row, col = self.current_pos

        # Calculate intended new position
        if action == 0:      # Up
            new_row, new_col = row - 1, col
        elif action == 1:    # Down
            new_row, new_col = row + 1, col
        elif action == 2:    # Left
            new_row, new_col = row, col - 1
        elif action == 3:    # Right
            new_row, new_col = row, col + 1
        else:
            raise ValueError("Invalid action")

        # Boundary handling
        if (new_row < 0 or new_row >= self.rows or
            new_col < 0 or new_col >= self.cols):
            # Stay in the same place and get penalty
            reward = self.boundary_penalty
            next_pos = self.current_pos
        else:
            next_pos = (new_row, new_col)

            # Check what is in the new cell
            if next_pos in self.obstacles:
                reward = self.obstacle_penalty
                # Option 1: bounce back (stay where you were)
                next_pos = self.current_pos
                # Option 2 (alternative): allow landing on obstacle but with heavy penalty
            elif next_pos == self.goal:
                reward = self.goal_reward
            else:
                reward = self.step_penalty

        self.current_pos = next_pos

        # Check if episode is finished
        done = False
        if self.current_pos == self.goal:
            done = True
        elif self.steps >= self.max_steps:
            done = True

        return self.current_pos, reward, done, {}

    def get_all_states(self):
        """Return list of all valid (non-obstacle) states."""
        states = []
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) not in self.obstacles:
                    states.append((r, c))
        return states

    def render(self):
        """Print a simple text representation of the grid."""
        symbols = {0: ".", 1: "#", 2: "S", 3: "G"}
        for r in range(self.rows):
            row_str = ""
            for c in range(self.cols):
                if (r, c) == self.current_pos and self.current_pos != self.goal:
                    row_str += "A "
                else:
                    row_str += symbols[self.grid[r, c]] + " "
            print(row_str)
        print()
        