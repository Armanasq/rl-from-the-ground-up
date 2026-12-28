"""The code of chapter 12, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example

A run is a list of steps (state, reward, next state, terminated), as in chapter 09.
"""
import random
import runpy
from pathlib import Path

import numpy as np

FLOOR = runpy.run_path(str(Path(__file__).parent / "../07-solving/scratch.py"))["FLOOR"]

ROOMS = range(1, 20)
TRUE = {room: (room - 10) / 10 for room in ROOMS}


def walk(rng):
    """A coin moves the robot through 19 rooms. The left exit pays -1, the right one 1."""
    room, steps, over = 10, [], False
    while not over:
        new = room + rng.choice([-1, 1])
        over = new in (0, 20)
        steps.append((room, {0: -1, 20: 1}.get(new, 0), new, over))
        room = new
    return steps


# ---------------------------------------------------------------- n steps, then the table
def n_step_target(v, run, t, n, gamma=1):
    """The next n rewards, then the value of the place reached."""
    target, factor = 0.0, 1.0
    for _, reward, new, terminated in run[t:t + n]:
        target += factor * reward
        factor *= gamma
    return target + (0 if terminated else factor * v[new])


def n_step_td(v, run, n, alpha, gamma=1):
    """The target of step t is ready n steps later; the table has changed only up to step t - 1 then."""
    for t, step in enumerate(run):
        v[step[0]] += alpha * (n_step_target(v, run, t, n, gamma) - v[step[0]])


# ---------------------------------------------------------------- all n at once
def lambda_targets(v, run, lam, gamma=1):
    """From the back: a mixture of next value and next target."""
    targets, later = [], None
    for _, reward, new, terminated in reversed(run):
        value = 0.0 if terminated else v[new]
        later = reward + gamma * (value if later is None
                                  else (1 - lam) * value + lam * later)
        targets.append(later)
    return targets[::-1]


# ---------------------------------------------------------------- the same without waiting
def td_lambda(v, run, alpha, lam, gamma=1):
    """Every TD error goes to all rooms, weighted by their traces."""
    trace = {}
    for state, reward, new, terminated in run:
        error = reward + (0 if terminated else gamma * v[new]) - v[state]
        trace[state] = trace.get(state, 0) + 1
        for room in trace:
            v[room] += alpha * error * trace[room]
            trace[room] *= gamma * lam


# ---------------------------------------------------------------- decisions on the floor of chapter 07
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}


class Floor:
    """The rooms of the larger floor, no slipping, stairs closed. Only the charger c pays, and it pays 1."""

    start = (0, 15)

    def __init__(self):
        self.at = {(r, c): mark for r, row in enumerate(FLOOR) for c, mark in enumerate(row) if mark in ".c"}
        self.rooms = [spot for spot, mark in self.at.items() if mark == "."]

    def step(self, room, action):
        new = room[0] + MOVES[action][0], room[1] + MOVES[action][1]
        new = new if new in self.at else room
        over = self.at[new] == "c"
        return new, int(over), over


def choose(q, room, epsilon, rng):
    if rng.random() < epsilon:
        return rng.choice(list(MOVES))
    top = max(q[room].values())
    return rng.choice([a for a in MOVES if q[room][a] == top])


def sarsa_lambda(env, q, alpha, lam, epsilon, rng, gamma=1, limit=20_000):
    """One episode of Sarsa with traces. Returns the number of moves."""
    room, trace = env.start, {}
    action = choose(q, room, epsilon, rng)
    for moves in range(1, limit + 1):
        new, reward, terminated = env.step(room, action)
        target = reward
        if not terminated:
            next_action = choose(q, new, epsilon, rng)
            target += gamma * q[new][next_action]
        error = target - q[room][action]
        # a fresh visit replaces what is left of an old one
        for other in MOVES:
            trace.pop((room, other), None)
        trace[room, action] = 1.0
        for (r, a), weight in list(trace.items()):
            q[r][a] += alpha * error * weight
            trace[r, a] = weight * gamma * lam
            if trace[r, a] < 1e-4:
                del trace[r, a]
        if terminated:
            break
        room, action = new, next_action
    return moves


def table(env):
    return {room: dict.fromkeys(MOVES, 0.0) for room in env.rooms}


if __name__ == "__main__":
    rng = random.Random(12)
    runs = [walk(rng) for _ in range(10)]
    typical = lambda v: np.sqrt(np.mean([(v[x] - TRUE[x]) ** 2 for x in ROOMS]))
    for name, learn in (("1 step", lambda v, r: n_step_td(v, r, 1, 0.4)), ("4 steps", lambda v, r: n_step_td(v, r, 4, 0.4)), ("lambda 0.8", lambda v, r: td_lambda(v, r, 0.3, 0.8))):
        v = dict.fromkeys(ROOMS, 0.0)
        for r in runs:
            learn(v, r)
        print(name, "typical error after 10 walks", round(typical(v), 3))
    env = Floor()
    for lam in (0, 0.9):
        q, rng = table(env), random.Random(1)
        first = sarsa_lambda(env, q, 0.5, lam, 0.05, rng, 0.95)
        changed = sum(x != 0 for row in q.values() for x in row.values())
        rest = sum(sarsa_lambda(env, q, 0.5, lam, 0.05, rng, 0.95) for _ in range(49))
        print("lambda", lam, "first run", first, "moves,", changed, "values changed, next 49 runs", rest)
