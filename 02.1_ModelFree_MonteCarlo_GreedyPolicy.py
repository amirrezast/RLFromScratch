import gymnasium as gym
from collections import defaultdict
import numpy as np
import random
import math


# Create the environment with human rendering
env = gym.make("Blackjack-v1")
gamma = 1
n_actions = env.action_space.n


state, info = env.reset()
print(state)
print(env.action_space.n)

def greedy_policy(state, Q, n_actions, epsilon=.1):
    if random.random() < epsilon:
        return random.randint(0, n_actions - 1)
    else:
        q_values = [Q[(state, action)] for action in range(n_actions)]
        best_action = max(q_values)

        best_action = [a for a, q in enumerate(q_values) if q == best_action]
        return random.choice(best_action)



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



G = 0


def mc_first_visit_Q_incremental(episode, Q, alpha, gamma):
    G = 0
    visited_state_action = set()

    for t in reversed(range(len(episode))):
        S_t, A_t, R_t1 = episode[t]
        G = R_t1 + gamma * G

        if (S_t, A_t) not in visited_state_action:
            visited_state_action.add((S_t, A_t))
            Q[(S_t, A_t)] = Q[(S_t, A_t)] + alpha * (G - Q[(S_t, A_t)])


def mc_first_visit_Q_Averaging(episode, Q, N, gamma):
    G = 0
    visited_state_action = set()

    for t in reversed(range(len(episode))):
        S_t, A_t, R_t1 = episode[t]
        G = R_t1 + gamma * G

        if (S_t, A_t) not in visited_state_action:
            visited_state_action.add((S_t, A_t))
            N[(S_t, A_t)] += 1
            Q[(S_t, A_t)] += (G - Q[(S_t, A_t)]) / N[(S_t, A_t)]
        if (S_t, A_t) == ((11, 2, 0), 0):
            print(Q[(S_t, A_t)])



Q = defaultdict(float)   # Q(s, a) = 0 initially
N = defaultdict(int)     # count of visits
epsilon = 0.1


def policy(state):
    return greedy_policy(state, Q, n_actions, epsilon)



def mc_control(num_episodes):
    for episode_num in range(1, num_episodes + 1):

        # GLIE: epsilon decays
        epsilon = 1 / math.log(episode_num + 1)


        def policy(state):
            return greedy_policy(state, Q, n_actions, epsilon)

        episode = generate_episode(env, policy)
        mc_first_visit_Q_Averaging(episode, Q, N, gamma)


mc_control(50000)



# print(Q[(20, 2, 0), 0])
# print(Q[(20, 2, 0), 1])
