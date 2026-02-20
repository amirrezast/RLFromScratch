import gymnasium as gym
import numpy as np

# Create the environment with human rendering
env = gym.make("Taxi-v3", render_mode="human")
# state, info = env.reset()

n_states = env.observation_space.n
n_actions = env.action_space.n

gamma = 0.85
threshold = 1e-5

policy = np.ones([n_states, n_actions]) / n_actions
Values = np.zeros(n_states)


# state_action_value_function
def Q_eval(x, u, V, gamma):
    q = 0
    for prob, next_state, reward, done in env.unwrapped.P[x][u]:
        if done:
            q += prob * reward
        else:
            q += prob * (reward + gamma * V[next_state])
    return q

# Value Iteration
def V_iteration(x, V, gamma):
    q_values = [Q_eval(x, action, V, gamma)
                for action in range(env.action_space.n)]
    return max(q_values)

# Value Iteration
while True:
    delta = 0
    new_Values = np.copy(Values)

    for s in range(n_states):
        new_Values[s] = V_iteration(s, Values, gamma)
        delta = max(delta, abs(new_Values[s] - Values[s]))

    Values = new_Values

    if delta < threshold:
        break


# Run the policy interactively
state, info = env.reset()


taxi_row, taxi_col, passenger, destination = env.unwrapped.decode(state)

grid = np.zeros((5, 5))

for s in range(n_states):
    row, col, p, d = env.unwrapped.decode(s)

    if p == passenger and d == destination:
        grid[row, col] = Values[s]

print("Taxi Value Grid Before Pickup\n")

for row in grid:
    for val in row:
        print(f"{val:8.2f}", end=" ")
    print()

print("\n")


taxi_row, taxi_col, passenger, destination = env.unwrapped.decode(state)

grid = np.zeros((5, 5))

for s in range(n_states):
    row, col, p, d = env.unwrapped.decode(s)

    if p == 4 and d == destination:
        grid[row, col] = Values[s]

print("Taxi Value Grid After Pickup\n")

for row in grid:
    for val in row:
        print(f"{val:8.2f}", end=" ")
    print()

print("\n")


Finished = False
step = 0

while not Finished:
    q_values = [Q_eval(state, a, Values, gamma) for a in range(n_actions)]
    best_action = np.argmax(q_values)

    next_state, reward, terminated, truncated, info = env.step(best_action)
    step += 1

    print(f"Step {step}: Take action {best_action}")

    Finished = terminated or truncated
    state = next_state

# Close environment
env.close()