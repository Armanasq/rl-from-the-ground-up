"""The code of chapter 02, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example and writes data/descent.json for the page
"""
import json
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- the slippery flat of chapter 01, unchanged
MAP = ["ABCs",
       "D#Ex",
       "FGHc"]
ENDS = {"s": 3, "x": -10, "c": 10}   # entering one ends the episode
MOVES = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
PLACE = {name: (r, c) for r, row in enumerate(MAP)
         for c, name in enumerate(row)}
SIDES = {"up": ("left", "right"), "down": ("left", "right"),
         "left": ("up", "down"), "right": ("up", "down")}
WEST = {"A": "down", "B": "right", "C": "down", "D": "down",
        "E": "down", "F": "right", "G": "right", "H": "right"}


def step(room, action):
    """One move: the next room, the reward, whether the episode ended."""
    r, c = PLACE[room]
    dr, dc = MOVES[action]
    r, c = r + dr, c + dc
    inside = 0 <= r < len(MAP) and 0 <= c < len(MAP[0])
    if not inside or MAP[r][c] == "#":
        return room, -1, False       # bumped: stay, and pay for it
    new = MAP[r][c]
    if new in ENDS:
        return new, ENDS[new], True
    return new, -1, False


def drive(rng, start="A", slip=0.2):
    """The total of one run on the west route, with slipping wheels."""
    room, total, ended = start, 0, False
    while not ended:
        action, u = WEST[room], rng.random()
        if u >= 1 - slip:
            action = SIDES[action][int(u >= 1 - slip / 2)]
        room, reward, ended = step(room, action)
        total += reward
    return total


# ---------------------------------------------------------------- one number, and the slope of its loss
def loss(w, samples):
    """Half the mean squared error of the prediction w."""
    return np.mean((w - samples) ** 2) / 2


def slope(w, samples):
    """The derivative of the loss: how fast it grows with w."""
    return np.mean(w - samples)


def descend(w, gradient, step_size, steps):
    """Gradient descent. Returns every w on the way."""
    path = [w]
    for _ in range(steps):
        w = w - step_size * gradient(w)
        path.append(w)
    return path


def follow_samples(w, samples, step_size):
    """One step per sample, of size step_size(n) for the n-th."""
    path = [w]
    for n, x in enumerate(samples, start=1):
        w = w - step_size(n) * (w - x)
        path.append(w)
    return path


# ---------------------------------------------------------------- several rooms, two weights
DISTANCE = {"H": 1, "G": 2, "F": 3, "D": 4, "A": 5}     # moves to the charger, if nothing slips
EXPECTED = {"H": 9.3562, "G": 8.1062, "F": 6.6999, "D": 5.4499, "A": 4.1177}   # by `totals` of chapter 01


def collect(n, rng):
    """n runs from random rooms: the distance and the total of each."""
    rooms = rng.choice(list(DISTANCE), size=n)
    d = np.array([DISTANCE[room] for room in rooms])
    totals = np.array([drive(rng, start=room) for room in rooms])
    return d, totals


def features(d, centre=0):
    """One row (1, d - centre) per run."""
    return np.stack([np.ones(len(d)), d - centre], axis=1)


def line_loss(w, X, y):
    return np.mean((X @ w - y) ** 2) / 2


def line_gradient(w, X, y):
    """The derivative with respect to each weight, in one vector."""
    return X.T @ (X @ w - y) / len(y)


def solve_line(X, y):
    """The weights at which the gradient is zero."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def learn_line(X, y, step_size):
    """Stochastic gradient descent: one row, one step."""
    w = np.zeros(X.shape[1])
    path = [w]
    for n, (x, target) in enumerate(zip(X, y), start=1):
        error = x @ w - target
        w = w - step_size(n) * error * x
        path.append(w)
    return np.array(path)


# ---------------------------------------------------------------- a gradient that checks another
def numerical_gradient(f, w, h=1e-5):
    """Try each weight a little up and a little down."""
    result = np.zeros_like(w)
    for i in range(len(w)):
        nudge = np.zeros_like(w)
        nudge[i] = h
        result[i] = (f(w + nudge) - f(w - nudge)) / (2 * h)
    return result


if __name__ == "__main__":
    totals = np.array([6, 6, 5, -13])
    print("mean", totals.mean(), "slope at 0:", slope(0, totals), "at 1:", slope(1, totals))
    print("step 0.5 from 0:", [round(float(w), 3) for w in descend(0.0, lambda w: slope(w, totals), 0.5, 5)])
    print("step 1/n:", [round(float(w), 3) for w in follow_samples(0.0, totals, lambda n: 1 / n)])

    X, y = features(np.array([1, 2])), np.array([10, 9])
    print("two samples, step 0.1:", learn_line(X, y, lambda n: 0.1).round(3).tolist())

    rng = np.random.default_rng(0)
    d, y = collect(2000, rng)
    X = features(d)
    w = solve_line(X, y)
    print("line from 2000 runs:", w.round(3), "gradient there:", line_gradient(w, X, y).round(12))
    w = np.array([1.0, 2.0])
    print("gradient", line_gradient(w, X, y), "checked", numerical_gradient(lambda w: line_loss(w, X, y), w))

    runs = [[d, drive(rng, start=room)] for room, d in DISTANCE.items() for _ in range(12)]
    page = {"distance": DISTANCE, "expected": EXPECTED, "runs": runs}
    (Path(__file__).parent / "data/descent.json").write_text(json.dumps(page) + "\n")
