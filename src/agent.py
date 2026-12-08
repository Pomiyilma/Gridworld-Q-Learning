 #Tabular Q-learning agent using epsilon-greedy action selection

import numpy as np
from collections import defaultdict

class QLearningAgent:  

  #Tabular = notebook, for each tile (state) there is up, down, left, right (4 actions that it can take from each box)
  #21 aren't obstacles  so 21 * 4 = 84  (but for huge things with many states === would've been neural networks)

    def __init__(self, actions, alpha=0.1, gamma=0.99, epsilon=0.1, epsilon_decay=0.995, min_epsilon=0.01):
        
        self.actions = actions
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon

        #Q table = dictionary of dictionaries, new states start off with 0
        self.Q = defaultdict(lambda: np.zeros(len(actions)))   #lambda = one line factory func, for each new tile run np.zeros(4) so a new fresh array comes for that tile  


    def choose_action(self, state, greedy=False):  #action chosen based on E-greedy policy

        #greedy=True or random num b/n 0 & 1 > E  : EXPLOITATION
        if greedy or np.random.random() >= self.epsilon:  
            q_values = self.Q[state]  #the saved q values (up-v, down-v, left-v, right-v)
            max_q = np.max(q_values)   #the highest value
            best_actions = np.where(q_values == max_q)[0]   #tie breaker randomly :) to be fair
            return int(np.random.choice(best_actions))

        #greedy=False or random num b/n 0 & 1 < E : EXPLORATION
        else:  
            return int(np.random.choice(self.actions))


    def learn(self, state, action, reward, next_state, done):

        current_q = self.Q[state][action]  #previous guess about how worth this move would be
                                           #target = what it is actually worth
        if done:
            target = reward  #true value is just the reward received right now (timeout + goal)
        else: 
            target = reward + self.gamma * np.max(self.Q[next_state])  #reward + discounted best future value

        self.Q[state][action] = current_q + self.alpha * (target - current_q)  #The real formula


    def decay_epsilon(self):  #called at train.py when done=True 
        self.epsilon = max(self.min_epsilon, self.epsilon * self.epsilon_decay)


    def get_q_table(self): #normal dicT and copies it so tampering with the Qtable doesn't mutate agent's live memory
        return {state: q_values.copy() for state, q_values in self.Q.items()}
        