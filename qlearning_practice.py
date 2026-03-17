import numpy as np
from matplotlib import pyplot as plt

n_states = 16
n_actions = 4 # i.e. 4 actions can be taken at each state
goal_state = 15 # qlearning will terminate when we transition into state 15

# initialize the Q-values
Q_table = np.zeros((n_states, n_actions))
Q_table_bellmans = np.zeros((n_states, n_actions))

# Set up hyperparameters
learning_rate = 0.8 # alpha
discount_factor = 0.95 # gamma
exploration_prob = 0.2 # epsilon
epochs = 1000 # number of training epochs/iterations

for epoch in range(epochs):

    current_state = np.random.randint(0, n_states)
    # for each training step randomize which state we start from
    use_TD = False # boolean to control whether the calculation is done with Temporal Difference Method or Bellman's

    while current_state != goal_state:
        if np.random.rand() < exploration_prob:
            # probability that we choose to explore rather than exploit
            action = np.random.randint(0, n_actions)
            # randomly select an action to test the reward
        else:
            # exploit, i.e. pick best known option from current state
            action = np.argmax(Q_table[current_state])
            # return the action which yields the larges known Q-value at our present state

        # move to the next state
        next_state = (current_state + 1) % n_states
        # calculate the reward of action
        reward = 1 if next_state == goal_state else 0

        ## USING THE TEMPORAL DIFFERENCE (TD) CALCULATION ##
        if(use_TD):
            # update Q-table
            Q_table[current_state, action] += learning_rate * (reward + (discount_factor * np.max(Q_table[next_state])) - Q_table[current_state, action])

        else:
            # update the Q-table with Bellman's instead
            Q_table[current_state, action] = reward + discount_factor*np.argmax(Q_table[next_state])
        # update current_state
        current_state = next_state


# Create plot of our learned Q-values
q_values_grid = np.max(Q_table, axis=1).reshape((4,4))

plt.figure(figsize=(6, 6))
plt.imshow(q_values_grid, cmap='coolwarm', interpolation='nearest')
plt.colorbar(label='Q-value')
plt.title('Learned Q-values for each state')
plt.xticks(np.arange(4), ['0', '1', '2', '3'])
plt.yticks(np.arange(4), ['0', '1', '2', '3'])
plt.gca().invert_yaxis() # to match grid layout
plt.grid(True)

# Annotating the Q-values on the grid
for i in range(4):
    for j in range(4):
        plt.text(j, i, f'{q_values_grid[i, j]:.2f}', ha='center', va='center', color='black')

plt.show()

# Print out learned Q-table
print("Learned Q-table: ", Q_table)