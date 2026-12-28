"""The code of chapter 10, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example and writes data/cliff.json for the page
"""
import json
import random
from pathlib import Path

import numpy as np

MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
ACTIONS = list(MOVES)


class Cliff:
    """Four rows of twelve. The last row is start, ten fields of cliff, goal."""

    rows, cols, start, goal = 4, 12, (3, 0), (3, 11)
    states = [(r, c) for r in range(3) for c in range(12)] + [(3, 0)]

    def move(self, state, action):
        """Next field, reward, terminated. No chance is involved."""
        r = min(max(state[0] + MOVES[action][0], 0), 3)
        c = min(max(state[1] + MOVES[action][1], 0), 11)
        if r == 3 and 0 < c < 11:
            return self.start, -100, False               # fallen, back to the start
        return (r, c), -1, (r, c) == self.goal


# ---------------------------------------------------------------- choose, step, choose, learn
def table(start=0.0):
    return {state: dict.fromkeys(ACTIONS, start) for state in Cliff.states}


def choose(q, state, epsilon, rng):
    if rng.random() < epsilon:
        return rng.choice(ACTIONS)
    top = max(q[state].values())
    return rng.choice([a for a in ACTIONS if q[state][a] == top])


def sarsa(env, q, alpha, epsilon, rng, gamma=1, start=None):
    """One episode. Learns in place and returns the total reward."""
    state, total, over = start or env.start, 0, False
    action = choose(q, state, epsilon, rng)
    while not over:
        new, reward, over = env.move(state, action)
        total += reward
        target = reward
        if not over:
            next_action = choose(q, new, epsilon, rng)
            target += gamma * q[new][next_action]
        q[state][action] += alpha * (target - q[state][action])
        if not over:
            state, action = new, next_action
    return total


# ---------------------------------------------------------------- average over the next action
def expected_value(q, state, epsilon):
    """What the policy's next action is worth on average."""
    values = q[state].values()
    average = sum(values) / len(values)
    return (1 - epsilon) * max(values) + epsilon * average


def expected_sarsa(env, q, alpha, epsilon, rng, gamma=1):
    state, total, over = env.start, 0, False
    while not over:
        action = choose(q, state, epsilon, rng)
        new, reward, over = env.move(state, action)
        total += reward
        target = reward
        if not over:
            target += gamma * expected_value(q, new, epsilon)
        q[state][action] += alpha * (target - q[state][action])
        state = new
    return total


def forgetful(env, q, alpha, epsilon, rng, gamma=1):
    """Sarsa with a mistake: the action used in the target is not the one taken next."""
    state, total, over = env.start, 0, False
    while not over:
        action = choose(q, state, epsilon, rng)
        new, reward, over = env.move(state, action)
        total += reward
        target = reward if over else reward + gamma * q[new][choose(q, new, epsilon, rng)]
        q[state][action] += alpha * (target - q[state][action])
        state = new
    return total


# ---------------------------------------------------------------- the exact answer for a player who errs
def best_soft(env, epsilon, gamma=1, tolerance=1e-10):
    """Values of the best policy among those that act at random with probability epsilon."""
    q = table()
    while True:
        new = table()
        for state in env.states:
            for action in ACTIONS:
                to, reward, over = env.move(state, action)
                new[state][action] = reward + (0 if over else gamma * expected_value(q, to, epsilon))
        if max(abs(new[s][a] - q[s][a]) for s in q for a in ACTIONS) < tolerance:
            return new
        q = new


def path(env, q, limit=60):
    """Where the greedy player goes."""
    state, seen, over = env.start, [env.start], False
    while not over and len(seen) < limit:
        state, _, over = env.move(state, max(q[state], key=lambda a: round(q[state][a], 9)))
        seen.append(state)
    return seen


def worth(env, q, epsilon):
    """The exact average total of a player who follows this table and errs with probability epsilon."""
    states = env.states
    P, r = np.zeros((len(states),) * 2), np.zeros(len(states))
    for i, state in enumerate(states):
        top = max(q[state].values())
        ties = [a for a in ACTIONS if q[state][a] == top]
        for a in ACTIONS:
            p = epsilon / 4 + (1 - epsilon) * (a in ties) / len(ties)
            new, reward, over = env.move(state, a)
            r[i] += p * reward
            if not over:
                P[i, states.index(new)] += p
    if epsilon == 0 and abs(np.linalg.det(np.eye(len(states)) - P)) < 1e-12:
        return -np.inf                                   # the greedy player never arrives
    return np.linalg.solve(np.eye(len(states)) - P, r)[states.index(env.start)]


def drive(row):
    """A fixed plan: up to this row, along it, and down at the end. Off the plan it returns to the row."""
    q = table()
    for (r, c), values in q.items():
        values["down" if c == 11 else "up" if r > row else "down" if r < row else "right"] = 1.0
    return q


if __name__ == "__main__":
    env = Cliff()
    for epsilon in (0, 0.02, 0.1):
        q = best_soft(env, epsilon) if epsilon else best_soft(env, 1e-9)
        print("epsilon", epsilon, "highest row", min(r for r, _ in path(env, q)), "worth", round(worth(env, q, epsilon), 2))
    print({row: [round(worth(env, drive(row), e), 1) for e in (0, 0.05, 0.1, 0.2)] for row in (2, 1, 0)})
    for learn in (sarsa, expected_sarsa, forgetful):
        q, rng = table(), random.Random(10)
        totals = [learn(env, q, 0.5, 0.1, rng) for _ in range(500)]
        print(learn.__name__, "last 100 episodes", np.mean(totals[-100:]), "highest row", min(r for r, _ in path(env, q)))
    page = {str(e): {str(row): round(worth(env, drive(row), e), 3) for row in (2, 1, 0)} | {"best": round(worth(env, best_soft(env, max(e, 1e-9)), e), 3), "row": min(r for r, _ in path(env, best_soft(env, max(e, 1e-9))))} for e in [x / 100 for x in range(0, 31)]}
    (Path(__file__).parent / "data/cliff.json").write_text(json.dumps(page) + "\n")
    print({e: x["row"] for e, x in page.items()})
