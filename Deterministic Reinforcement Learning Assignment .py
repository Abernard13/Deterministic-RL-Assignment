import numpy as np

# Define environment parameters (example grid 3x4)
# States indexed 0 to 11 in row-major order
n_states = 12
actions = ['U', 'D', 'L', 'R']  # Up, Down, Left, Right

# Transition and rewards for the deterministic environment
# Each entry: (next_state, reward)

transitions = {
    0: {'U': (0, 0), 'D': (4, 0), 'L': (0, 0), 'R': (1, 0)},
    1: {'U': (1, 0), 'D': (5, -10), 'L': (0, 0), 'R': (2, 0)},
    2: {'U': (2, 0), 'D': (6, 0), 'L': (1, 0), 'R': (3, +10)},
    3: {'U': (3, 0), 'D': (7, 0), 'L': (2, 0), 'R': (3, 0)},
    4: {'U': (0, 0), 'D': (8, 0), 'L': (4, 0), 'R': (5, 0)},
    5: {'U': (1, -10), 'D': (9, -20), 'L': (4, 0), 'R': (6, 0)},
    6: {'U': (2, 0), 'D': (10, 0), 'L': (5, 0), 'R': (7, 0)},
    7: {'U': (3, +10), 'D': (11, 20), 'L': (6, 0), 'R': (7, 0)},
    8: {'U': (4, 0), 'D': (8, 0), 'L': (8, 0), 'R': (9, 0)},
    9: {'U': (5, -20), 'D': (9, 0), 'L': (8, 0), 'R': (10, 0)},
    10: {'U': (6, 0), 'D': (10, 0), 'L': (9, 0), 'R': (11, 0)},
    11: {'U': (7, 20), 'D': (11, 0), 'L': (10, 0), 'R': (11, 0)},
}

terminal_states = [5, 7, 9, 11]

def is_terminal(s):
    return s in terminal_states


def value_iteration(gamma, theta=1e-4):
    V = np.zeros(n_states)
    while True:
        delta = 0
        for s in range(n_states):
            if is_terminal(s):
                continue
            v = V[s]
            action_values = []
            for a in actions:
                next_s, r = transitions[s][a]
                action_values.append(r + gamma * V[next_s])
            V[s] = max(action_values)
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    policy = []
    for s in range(n_states):
        if is_terminal(s):
            policy.append(None)
            continue
        action_values = []
        for a in actions:
            next_s, r = transitions[s][a]
            action_values.append(r + gamma * V[next_s])
        max_a = actions[np.argmax(action_values)]
        policy.append(max_a)
    return V, policy


def policy_evaluation(policy, gamma, theta=1e-4):
    V = np.zeros(n_states)
    while True:
        delta = 0
        for s in range(n_states):
            if is_terminal(s):
                continue
            v = V[s]
            a = policy[s]
            next_s, r = transitions[s][a]
            V[s] = r + gamma * V[next_s]
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    return V


def policy_iteration(gamma):
    policy = [actions[0] if not is_terminal(s) else None for s in range(n_states)]
    while True:
        V = policy_evaluation(policy, gamma)
        policy_stable = True
        for s in range(n_states):
            if is_terminal(s):
                continue
            old_action = policy[s]
            action_values = []
            for a in actions:
                next_s, r = transitions[s][a]
                action_values.append(r + gamma * V[next_s])
            best_action = actions[np.argmax(action_values)]
            policy[s] = best_action
            if old_action != best_action:
                policy_stable = False
        if policy_stable:
            break
    return V, policy


def q_learning(gamma, alpha=0.1, episodes=1000):
    Q = np.zeros((n_states, len(actions)))
    for _ in range(episodes):
        s = np.random.choice([s for s in range(n_states) if not is_terminal(s)])
        while not is_terminal(s):
            a_idx = np.random.choice(len(actions))  # explore randomly (no epsilon decay for simplicity)
            a = actions[a_idx]
            next_s, r = transitions[s][a]
            q_next_max = max(Q[next_s])
            Q[s, a_idx] = Q[s, a_idx] + alpha * (r + gamma * q_next_max - Q[s, a_idx])
            s = next_s
    policy = []
    for s in range(n_states):
        if is_terminal(s):
            policy.append(None)
        else:
            best_a_idx = np.argmax(Q[s])
            policy.append(actions[best_a_idx])
    # Calculate state values from Q
    V = np.max(Q, axis=1)
    return V, policy


def print_results(V, policy, gamma):
    print(f"Results for discount factor gamma={gamma}:")
    print("State values:")
    for s in range(n_states):
        print(f"V({s}) = {V[s]:.2f}", end=", ")
        if (s+1) % 4 == 0:
            print()
    print("Policy (actions):")
    for s in range(n_states):
        print(f"{policy[s]} ", end="")
        if (s+1) % 4 == 0:
            print()
    print("-" * 40)


def main():
    gammas = [0.9, 0.5, 0.1]

    print("Value Iteration Results")
    for gamma in gammas:
        V, policy = value_iteration(gamma)
        print_results(V, policy, gamma)

    print("\nPolicy Iteration Results")
    for gamma in gammas:
        V, policy = policy_iteration(gamma)
        print_results(V, policy, gamma)

    print("\nQ-Learning Results")
    for gamma in gammas:
        V, policy = q_learning(gamma)
        print_results(V, policy, gamma)


if __name__ == "__main__":
    main()
