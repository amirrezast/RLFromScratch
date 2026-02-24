import gymnasium as gym
from collections import defaultdict
import numpy as np


# Create the environment with human rendering
env = gym.make("Blackjack-v1")
gamma = 1


state, info = env.reset()
print(state)


def policy(state):
    player_sum, dealer_card, usable_ace = state
    if player_sum >= 20:
        return 0
    else:
        return 1


def generate_episode(env, policy):
    episode = []
    state, info = env.reset()
    done = False

    while not done:
        action = policy(state)
        next_state, reward, terminated, truncated, info = env.step(action)

        episode.append((state, action, reward))

        done = terminated or truncated
        state = next_state

    return episode

episode = generate_episode(env, policy)
print(episode)


G = 0

def mc_first_visit(episode, V, N, gamma):
    G = 0
    visited_state = set()

    for t in reversed(range(len(episode))):
        S_t, A_t, R_t1 = episode[t]
        G = R_t1 + gamma * G

        if S_t not in visited_state:
            visited_state.add(S_t)
            N[S_t] += 1
            V[S_t] += (G - V[S_t]) / N[S_t]




V = defaultdict(float)   # V(s) = 0 initially
N = defaultdict(int)     # count of visits


def mc_train(num_episodes, V, N, gamma):
    for n in range(num_episodes):
        episode = generate_episode(env, policy)
        mc_first_visit(episode, V, N, gamma)


mc_train(50000, V, N, gamma)



print(V[(20, 2, 0)])
print(V[(13, 2, 1)])