import gymnasium as gym
import numpy as np


# Create the environment with text rendering
env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="ansi")
state, info = env.reset()

n_states = env.observation_space.n
n_actions = env.action_space.n


gamma = .85
threshold  = 1e-5

policy = np.ones([n_states, n_actions]) / n_actions
Values = np.zeros(n_states)

# Render the grid as text
grid = env.render()
print(Values)



# state_action_value_function
def Q_eval(x, u, V, gamma):
    q = 0
    for prob, next_state, reward, done in env.unwrapped.P[x][u]:
        q = q + prob * (reward + gamma * V[next_state])
    return q

# state_value_function
def V_eval(x, V, gamma, policy):
    v = 0
    for action in range(env.action_space.n):
        q = Q_eval(x, action, V, gamma)
        v = v + policy[x][action] * q
    return v


iteration_needed = 0
while True:
    delta = 0
    new_Values = np.copy(Values)

    for s in range(n_states):
        new_Values[s] = V_eval(s, Values, gamma, policy)
        delta = max(delta, abs(new_Values[s] - Values[s]))

    Values = new_Values
    iteration_needed += 1
    if delta < threshold:
        break

grid_values = Values.reshape(4, 4)

for row in grid_values:
    for val in row:
        print(f"{val:6.3f}", end=" ")
    print()
print(grid)
# Close environment
env.close()


states, info = env.reset()
Finished = False

print("Initial State: \n")
print(env.render())

step = 0

while not Finished:
    q_values = [Q_eval(state, a, Values, gamma) for a in range(n_actions)]

    best_action = np.argmax(q_values)

    next_state, reward, terminated, truncated, info = env.step(best_action)

    step += 1
    print(f"Step: {step}: Take action: {best_action}")
    print(env.render())

    Finished = terminated or truncated
    state = next_state


# Close environment
env.close()
print(iteration_needed)