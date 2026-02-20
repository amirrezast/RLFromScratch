import gymnasium as gym
import numpy as np

# Create the environment with human rendering
# env = gym.make("FrozenLake-v1", is_slippery=False, render_mode="human")
env = gym.make("Taxi-v3", render_mode="human")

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

# Policy Iteration
def expected_value_update(x, V, gamma, policy):
    v = 0
    for action in range(n_actions):
        q = Q_eval(x, action, V, gamma)
        v += policy[x][action] * q
    return v

# Value Iteration
iteration = 0

while True:
    # ----- Policy Evaluation (truncated) -----
    for _ in range(5):  # 5 sweeps
        delta = 0
        new_Values = np.copy(Values)

        for s in range(n_states):
            new_Values[s] = expected_value_update(s, Values, gamma, policy)
            delta = max(delta, abs(new_Values[s] - Values[s]))

        Values = new_Values

        if delta < threshold:
            break

        # grid_values = Values.reshape(4, 4)
        # print("State Values:")
        # for row in grid_values:
        #     for val in row:
        #         print(f"{val:6.3f}", end=" ")
        #     print()

    # ----- Policy Improvement -----
    policy_stable = True

    for s in range(n_states):
        old_action = np.argmax(policy[s])

        q_values = [Q_eval(s, a, Values, gamma) for a in range(n_actions)]
        best_action = np.argmax(q_values)

        if old_action != best_action:
            policy_stable = False

        policy[s] = np.zeros(n_actions)
        policy[s][best_action] = 1.0

    iteration += 1

    if policy_stable:
        break

print(iteration)

# grid_values = Values.reshape(4, 4)
# print("State Values:")
# for row in grid_values:
#     for val in row:
#         print(f"{val:6.3f}", end=" ")
#     print()

# Run the policy interactively
state, info = env.reset()
Finished = False

step = 0

while not Finished:

    best_action = np.argmax(policy[state])

    next_state, reward, terminated, truncated, info = env.step(best_action)
    step += 1

    print(f"Step {step}: Take action {best_action}")
    Finished = terminated or truncated
    state = next_state


# Close environment
env.close()