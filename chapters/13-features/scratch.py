"""The code of chapter 13, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example, about 10 seconds
"""
import math

import numpy as np


# ---------------------------------------------------------------- a corridor without rooms
def drive(rng):
    """The position is any number between 0 and 1. The left end pays -1, the right end 1."""
    x, steps, over = 0.5, [], False
    while not over:
        new = x + rng.uniform(-0.2, 0.2)
        over = not 0 < new < 1
        steps.append((x, 0 if not over else 1 if new >= 1 else -1, new, over))
        x = new
    return steps


# ---------------------------------------------------------------- features: what the learner sees of a position
def boxes(count):
    """The corridor in equal pieces. One feature is 1, the others are 0."""
    def features(x):
        out = np.zeros(count)
        out[min(int(x * count), count - 1)] = 1
        return out
    return features


def tiles(grids, width):
    """Several grids of boxes, each shifted a little."""
    count = math.ceil(1 / width) + 1

    def features(x):
        out = np.zeros((grids, count))
        for g in range(grids):
            out[g, int(x / width + g / grids)] = 1
        return out.ravel()
    return features


def line(x):
    return np.array([1.0, x])


# ---------------------------------------------------------------- TD with weights
def td_step(w, x, reward, x_new, alpha, gamma=1):
    """x and x_new are feature vectors. x_new is None after an end."""
    target = reward + (0 if x_new is None else gamma * (w @ x_new))
    error = target - w @ x
    w += alpha * error * x
    return error


def learn(features, runs, alpha, gamma=1):
    w = np.zeros(len(features(0.5)))
    for run in runs:
        for x, reward, new, terminated in run:
            td_step(w, features(x), reward, None if terminated else features(new), alpha, gamma)
    return w


def fixed_point(features, runs, gamma=1):
    """The weights at which the TD updates of these runs cancel. No step size."""
    size = len(features(0.5))
    A, b = np.zeros((size, size)), np.zeros(size)
    for run in runs:
        for x, reward, new, terminated in run:
            f = features(x)
            f_new = 0 if terminated else gamma * features(new)
            A += np.outer(f, f - f_new)
            b += reward * f
    return np.linalg.lstsq(A, b, rcond=None)[0]


# ---------------------------------------------------------------- a car that is too weak for the hill
class Car:
    """Mountain car, with the numbers of Sutton and Barto (2018), pp. 245-246."""

    def reset(self, rng):
        self.x, self.v = rng.uniform(-0.6, -0.4), 0.0
        return self.x, self.v

    def step(self, push):
        """push is -1, 0 or 1."""
        self.v = min(max(self.v + 0.001 * push - 0.0025 * math.cos(3 * self.x), -0.07), 0.07)
        self.x = min(max(self.x + self.v, -1.2), 0.5)
        if self.x == -1.2:
            self.v = max(self.v, 0.0)
        return (self.x, self.v), -1, self.x >= 0.5


GRIDS = np.arange(8)


def car_tiles(state):
    """The active tile in each of 8 shifted grids of 9 x 9 tiles, 8 for the range and one for the shift."""
    x, v = 8 * (state[0] + 1.2) / 1.7, 8 * (state[1] + 0.07) / 0.14
    return GRIDS, (x + GRIDS / 8).astype(int), (v + GRIDS * 3 % 8 / 8).astype(int)


def sarsa_with_tiles(episodes, alpha, rng, epsilon=0.0, limit=10_000):
    """One table of tile weights per action. A value is the sum of 8 weights."""
    w, moves, car = np.zeros((3, 8, 9, 9)), [], Car()

    def choose(state):
        active = car_tiles(state)
        q = w[(slice(None), *active)].sum(axis=1)
        a = int(rng.integers(3)) if rng.random() < epsilon else int(rng.choice(np.flatnonzero(q == q.max())))
        return a, (a, *active), q[a]

    for _ in range(episodes):
        a, active, value = choose(car.reset(rng))
        for t in range(1, limit + 1):
            state, reward, terminated = car.step(a - 1)
            if terminated:
                w[active] += alpha / 8 * (reward - value)
                break
            a, new_active, new_value = choose(state)
            w[active] += alpha / 8 * (reward + new_value - value)
            active, value = new_active, w[new_active].sum()
        moves.append(t)
    return w, moves


# ---------------------------------------------------------------- two rooms and one weight
def push_apart(w, alpha, gamma, k, rounds):
    """The first room is worth w, the second 2w. All rewards are 0, so w should become 0."""
    path = [w]
    for _ in range(rounds):
        for _ in range(k):                               # k updates in the first room
            w += alpha * (gamma * 2 * w - w) * 1
            path.append(w)
        w += alpha * (0 - 2 * w) * 2                     # one in the second, which leads to the end
        path.append(w)
    return path


if __name__ == "__main__":
    rng = np.random.default_rng(13)
    runs = [drive(rng) for _ in range(200)]
    seen = [step[0] for run in runs for step in run]
    print(len(seen), "steps,", len(set(seen)), "different positions")
    for name, features, alpha in (("10 boxes", boxes(10), 0.1), ("8 grids", tiles(8, 0.2), 0.1 / 8), ("a line", line, 0.1)):
        w = learn(features, runs, alpha)
        print(f"{name:9s} values at 0.1, 0.5, 0.9:", [round(float(w @ features(x)), 2) for x in (0.1, 0.5, 0.9)])
    print("fixed point of 10 boxes:", np.round(fixed_point(boxes(10), runs), 2))
    moves = sarsa_with_tiles(200, 0.5, rng)[1]
    print("car: first episode", moves[0], "moves, episodes 151 to 200:", np.mean(moves[150:]))
    for k in (1, 6, 7, 12):
        print(k, "updates in the first room for each one in the second, weight after 50 rounds", f"{push_apart(1.0, 0.1, 0.9, k, 50)[-1]:.2g}")
