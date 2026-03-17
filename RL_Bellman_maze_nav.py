# https://www.geeksforgeeks.org/machine-learning/q-learning-in-python/
# https://www.geeksforgeeks.org/machine-learning/bellman-equation/
# https://www.geeksforgeeks.org/machine-learning/ml-reinforcement-learning-algorithm-python-implementation-using-q-learning/

import numpy as np
from matplotlib import pyplot as plt

# consider a maze environment where an agent's goal is to reach the end state
# on the path there are states with hazards with Reward -1

# [X, X, X, E]
# [X, 0, X, H]
# [X, X, X, X]
# X represents a valid path, 0 a blockage (no movement to the state allowed), H a hazard, and E the end goal
n_states = 11
n_actions = 4
start_state = (2, 0)
goal_state = (0, 3)
possible_actions = ['Up', 'Down', 'Left', 'Right']

Q_table = np.zeros((n_states, n_actions))

# Set up hyperparameters
learning_rate = 0.8 # alpha
discount_factor = 0.95 # gamma
exploration_prob = 0.2 # epsilon
epochs = 1 #1000 # number of training epochs/iterations


def check_actions(state_pair):
    avail_actions = possible_actions
    row = state_pair[0]
    column = state_pair[1]

    if column == 0:
        avail_actions.pop('Left')
    if column == 3:
        avail_actions.pop('Right')
    if row == 0:
        avail_actions.pop('Up')
    if row == 2:
        avail_actions.pop('Down')
    
    # special condition of barrier in maze/ impossible state
    # no state at (1, 1)
    if state_pair == (1, 0):
        avail_actions.pop('Right')
    elif state_pair == (2, 1):
        avail_actions.pop('Up')
    elif state_pair == (1, 2):
        avail_actions.pop('Left')
    elif state_pair == (0, 1):
        avail_actions.pop('Down')

    return avail_actions



for epoch in range(epochs):

    current_state = start_state

    while current_state != goal_state:
        if np.random.rand() < exploration_prob:
            # randomly select from available actions
            avail_actions = check_actions(current_state)
            n_actions = len(avail_actions)

            action_idx = np.random.randint(0, n_actions)
            action = avail_actions[action_idx]
        else:
            # exploit, i.e. pick best known option from current state
            action = np.argmax(Q_table[current_state])
            # return the action which yields the larges known Q-value at our present state

        ##### UNFINISHED ########
        # Need to revise Q_table storage to allow lookup via coords

        # move to the next state
        next_state = (current_state + 1) % n_states
        # calculate the reward of action
        reward = 1 if next_state == goal_state else 0


        # update the Q-table with Bellman's instead
        Q_table[current_state, action] = reward + discount_factor*np.argmax(Q_table[next_state])
        # update current_state
        current_state = next_state