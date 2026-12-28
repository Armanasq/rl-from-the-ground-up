"""The code of chapter 11, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example and writes data/q.json for the page
"""
import json
import random
import runpy
from pathlib import Path

import numpy as np

here = Path(__file__).parent
flat = runpy.run_path(str(here / "../05-decisions/scratch.py"))
cliff = runpy.run_path(str(here / "../10-sarsa/scratch.py"))
Flat, ROOMS, ACTIONS = flat["Flat"], flat["ROOMS"], list(flat["MOVES"])


# ---------------------------------------------------------------- one update
def q_learning_update(q, state, action, reward,
                      next_state, terminated, alpha, gamma):
    next_value = 0.0 if terminated else q[next_state].max()
    target = reward + gamma * next_value

    td_error = target - q[state, action]
    q[state, action] += alpha * td_error


# ---------------------------------------------------------------- choose, move, learn
def choose(q, state, epsilon, rng):
    """Mostly an action that looks best, sometimes any action."""
    if rng.random() < epsilon:
        return int(rng.integers(len(q[state])))
    best = np.flatnonzero(q[state] == q[state].max())
    return int(rng.choice(best))


def q_learning(env, episodes, alpha, epsilon, gamma=1.0, start=0.0, seed=0):
    """Returns the table and the total of every episode. alpha is a number or a function of the visits."""
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    q = np.full((len(ROOMS), len(ACTIONS)), start)
    visits = np.zeros_like(q)
    totals = []
    for _ in range(episodes):
        room, _ = env.reset()
        total, over = 0, False
        while not over:
            s = ROOMS.index(room)
            a = choose(q, s, epsilon, rng)
            room, reward, terminated, truncated, _ = env.step(ACTIONS[a])
            visits[s, a] += 1
            size = alpha(visits[s, a]) if callable(alpha) else alpha
            new = None if terminated else ROOMS.index(room)
            q_learning_update(q, s, a, reward,
                              new, terminated, size, gamma)
            total += reward
            over = terminated or truncated
        totals.append(total)
    return q, totals


def best_table(env, gamma=1.0, after_end=0.0):
    """The exact table, by sweeps with the probabilities of chapter 05. after_end is what a faulty program adds at an end."""
    q = np.zeros((len(ROOMS), len(ACTIONS)))
    for _ in range(2000):
        v = q.max(1)
        q = np.array([[sum(p * (reward + gamma * (v[ROOMS.index(new)] if new in ROOMS else after_end))
                           for (new, reward), p in env.table(room, action).items())
                       for action in ACTIONS] for room in ROOMS])
    return q


# ---------------------------------------------------------------- along the cliff
def q_on_cliff(env, q, alpha, epsilon, rng, gamma=1):
    """One episode of Q-learning with the table and the rules of chapter 10."""
    state, total, over = env.start, 0, False
    while not over:
        action = cliff["choose"](q, state, epsilon, rng)
        new, reward, over = env.move(state, action)
        total += reward
        target = reward + (0 if over else gamma * max(q[new].values()))
        q[state][action] += alpha * (target - q[state][action])
        state = new
    return total


# ---------------------------------------------------------------- the maximum of noisy numbers
def two_rooms(double, episodes, rng, choices=10, mean=-0.1, alpha=0.1, epsilon=0.1):
    """From A one can leave for 0 or enter B, where every choice pays about `mean`.

    Returns for each episode whether the learner entered B, and what it believes B to be worth.
    """
    A, B = [[0.0, 0.0], [0.0, 0.0]], [[0.0] * choices, [0.0] * choices]      # two tables; the plain learner uses the first
    entered, belief = [], []

    def pick(rows):
        looks = [x + y for x, y in zip(*rows)] if double else rows[0]
        top = max(looks)
        return rng.randrange(len(looks)) if rng.random() < epsilon else rng.choice([i for i, x in enumerate(looks) if x == top])

    for _ in range(episodes):
        first = pick(A)                                  # 0 leaves, 1 enters B
        one = rng.randrange(2) if double else 0          # the table that learns
        two = 1 - one if double else 0                   # the table that judges
        if first == 1:
            chosen = B[one].index(max(B[one]))
            A[one][1] += alpha * (B[two][chosen] - A[one][1])
            b = pick(B)
            one = rng.randrange(2) if double else 0
            B[one][b] += alpha * (rng.gauss(mean, 1) - B[one][b])
        entered.append(first)
        belief.append((A[0][1] + A[1][1]) / 2 if double else A[0][1])
    return entered, belief


def forecast(means, pulls, rng):
    """Try every choice some times. How good does the best one look, plainly and to a second opinion?"""
    one = [np.mean(rng.normal(m, 1, pulls)) for m in means]
    two = [np.mean(rng.normal(m, 1, pulls)) for m in means]
    return max(one), two[int(np.argmax(one))]


if __name__ == "__main__":
    q = np.array([[2.0, 0.0], [5.0, 1.0]])
    q_learning_update(q, 0, 0, 1.0, 1, False, 0.3, 0.9)
    print("one update:", q[0, 0])
    env = Flat()
    exact = best_table(env)
    learned, totals = q_learning(env, 5000, alpha=0.1, epsilon=0.1)
    print("arrows", [ACTIONS[a] for a in learned.argmax(1)], "exact", [ACTIONS[a] for a in exact.argmax(1)])
    print("largest error", np.abs(learned - exact).max().round(2), "in A", learned[0].round(2), exact[0].round(2))
    env.reset(seed=0)
    page = {"map": flat["MAP"], "exact": {r: dict(zip(ACTIONS, exact[i].round(4).tolist())) for i, r in enumerate(ROOMS)},
            "next": {r: {a: [[round(p, 3), new] for (new, _), p in env.table(r, a).items()] for a in ACTIONS} for r in ROOMS}}
    (here / "data/q.json").write_text(json.dumps(page) + "\n")
    c, rng = cliff["Cliff"](), random.Random(1)
    t = cliff["table"]()
    totals = [q_on_cliff(c, t, 0.5, 0.1, rng) for _ in range(500)]
    print("cliff, last 100", np.mean(totals[-100:]), "moves of the greedy route", len(cliff["path"](c, t)) - 1)
    for double in (False, True):
        runs = [two_rooms(double, 300, random.Random(k)) for k in range(500)]
        print("double" if double else "plain", "enters B in the last 50 episodes", np.mean([r[0][250:] for r in runs]).round(3), "believes", np.mean([r[1][-1] for r in runs]).round(3))
