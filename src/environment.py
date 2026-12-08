import numpy as np

#1. Could've : the episode self.max_steps = 100   
#2. Could've : landing on an obstacle but with BIG penalty (instead of bouncing back)
#3. Could've : done = True for both goal state and out-of-step (truncation, it's is own thing)

class GridWorld:  #a class bc later when train.py calls env = GridWorld() , instatiation (all action up)

    def __init__(self, rows=5, cols=5, max_steps=100,
                 step_penalty=-1, obstacle_penalty=-10,
                 goal_reward=50, boundary_penalty=-1):
        self.rows = rows
        self.cols = cols

        # 0 = empty (.) , 1 = obstacle (#) , 2 = start (S) , 3 = goal (G)

        #LAYOUT
        self.grid = np.zeros((rows, cols), dtype=int)

        self.start = (0, 0)   #placing S, G, and #        
        self.goal = (rows-1, cols-1)
        self.obstacles = [(1, 1), (1, 3), (3, 1), (3, 3)]

        self.grid[self.start] = 2   #self.grid[(0, 0)] becomes 2 
        self.grid[self.goal] = 3   #self.grid[(rows - 1, cols - 1)] becomes 3
        for obs in self.obstacles:
            self.grid[obs] = 1

        #ACTION
        self.actions = [0, 1, 2, 3]
        self.action_names = {   #just a dict forr a lookup
            0: "Up",
            1: "Down",  
            2: "Left",
            3: "Right"
        }

        #REWARDS
        self.step_penalty = step_penalty       #for normal / exploring steps (so we get a route that's as short as possible)
        self.obstacle_penalty = obstacle_penalty
        self.goal_reward = goal_reward
        self.boundary_penalty = boundary_penalty

        #EPISODE
        self.max_steps = max_steps
        self.current_pos = None  #til the game starts
        self.steps = 0


    def reset(self):    #after end of every episode 
        self.current_pos = self.start
        self.steps = 0
        return self.current_pos


    def step(self, action):   #after every action, this returns = next_state, reward, done, info
     
        self.steps += 1
        row, col = self.current_pos  #unpacking (row, col)

        #MOVEMENT RULE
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

        #BOUNDARY RULE
        if (new_row < 0 or new_row >= self.rows or new_col < 0 or new_col >= self.cols):
            reward = self.boundary_penalty   # -1
            next_pos = self.current_pos   # stays where it was
        else:
            next_pos = (new_row, new_col)

            if next_pos in self.obstacles:
                reward = self.obstacle_penalty  # -10
                next_pos = self.current_pos  #where it was (bouncing back)
            elif next_pos == self.goal:
                reward = self.goal_reward  # +50
            else:
                reward = self.step_penalty  # -1

        self.current_pos = next_pos  #moving it after all that logic

        #CHECK EPISODE DONE
        reached_goal = self.current_pos == self.goal
        timed_out = (not reached_goal) and (self.steps >= self.max_steps)
        done = reached_goal or timed_out

        return self.current_pos, reward, done, {
            "goal_reached": reached_goal,
            "truncated": timed_out
        }

    def get_all_states(self): #all valid (non-obstacle) states [But the agent won't be using it, discovers as it goes]
        states = []
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) not in self.obstacles:
                    states.append((r, c))
        return states

    def render(self): #text representation of the grid
        symbols = {0: ".", 1: "#", 2: "S", 3: "G"}
        for r in range(self.rows):
            row_str = ""
            for c in range(self.cols):
                if (r, c) == self.current_pos and self.current_pos != self.goal:
                    row_str += "A "   #where agent is
                else:
                    row_str += symbols[self.grid[r, c]] + " "
            print(row_str)
        print()
