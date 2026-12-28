"""The code of chapter 09, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example

A run is a list of steps (state, reward, next state, terminated).
"""
import random
import runpy
from pathlib import Path

import numpy as np

six = runpy.run_path(str(Path(__file__).parent / "../06-values/scratch.py"))


# ---------------------------------------------------------------- the corridor of chapter 05, a little longer
ROOMS = [1, 2, 3, 4, 5]
TRUE = {room: room / 6 for room in ROOMS}


def walk(rng):
    """One run of a coin from the middle. Leaving on the right pays 1."""
    room, steps, over = 3, [], False
    while not over:
        new = room + rng.choice([-1, 1])
        over = new in (0, 6)
        steps.append((room, int(new == 6), new, over))
        room = new
    return steps


# ---------------------------------------------------------------- two ways to learn from a run
def td(v, run, alpha, gamma=1):
    """After a step, move the value towards reward plus next value."""
    for state, reward, new, terminated in run:
        target = reward + (0 if terminated else gamma * v[new])
        v[state] += alpha * (target - v[state])


def monte_carlo(v, run, alpha, gamma=1):
    """After the run, move every value towards the return that followed."""
    later, targets = 0.0, []
    for state, reward, _, _ in reversed(run):
        later = reward + gamma * later
        targets.append((state, later))
    for state, target in reversed(targets):
        v[state] += alpha * (target - v[state])


def rms(v):
    """The typical error in the corridor."""
    return np.sqrt(np.mean([(v[room] - TRUE[room]) ** 2 for room in ROOMS]))


# ---------------------------------------------------------------- everything there is in a few runs
def batch(runs, learn, alpha, start=0.0, tolerance=1e-10):
    """Go through the same runs again and again until nothing changes."""
    v = {step[0]: start for run in runs for step in run}
    while True:
        total = dict.fromkeys(v, 0.0)
        for run in runs:
            for step in run:                             # each change is computed from the same old values
                total[step[0]] += learn(v, run, step)
        for state in v:
            v[state] += alpha * total[state]
        if max(abs(alpha * x) for x in total.values()) < tolerance:
            return v


def td_error(v, run, step):
    state, reward, new, terminated = step
    return reward + (0 if terminated else v[new]) - v[state]


def mc_error(v, run, step):
    place = next(i for i, other in enumerate(run) if other is step)
    return sum(other[1] for other in run[place:]) - v[step[0]]


def model_values(runs):
    """Count what happened, take the shares for the truth, and solve v = r + P v."""
    states = sorted({step[0] for run in runs for step in run})
    P, r, n = np.zeros((len(states),) * 2), np.zeros(len(states)), np.zeros(len(states))
    for run in runs:
        for state, reward, new, terminated in run:
            i = states.index(state)
            n[i] += 1
            r[i] += reward
            if not terminated:
                P[i, states.index(new)] += 1
    v = np.linalg.solve(np.eye(len(states)) - P / n[:, None], r / n)
    return dict(zip(states, v))


EIGHT = [[("A", 0, "B", False), ("B", 0, None, True)]] + 6 * [[("B", 1, None, True)]] + [[("B", 0, None, True)]]


# ---------------------------------------------------------------- a clock that cuts the runs
def cut_run(flat, limit, honest):
    """The robot with the die, stopped by a clock. An honest record does not call that an end."""
    room, _ = flat.reset()
    run, over = [], False
    while not over and len(run) < limit:
        new, reward, over, *_ = flat.step(flat.rng.choice(list(six["MOVES"])))
        run.append((room, reward, new, over))
        room = new
    if not over and not honest:
        run[-1] = (*run[-1][:3], True)
    return run


if __name__ == "__main__":
    rng = random.Random(9)
    for name, learn, alpha in (("TD", td, 0.05), ("Monte Carlo", monte_carlo, 0.02)):
        v = dict.fromkeys(ROOMS, 0.5)
        for _ in range(100):
            learn(v, walk(rng), alpha)
        print(name, {room: round(x, 2) for room, x in v.items()}, "typical error", round(rms(v), 3))
    print("eight runs, TD", batch(EIGHT, td_error, 0.05), "Monte Carlo", batch(EIGHT, mc_error, 0.05), "model", model_values(EIGHT))
    flat = six["Flat"]()
    flat.reset(seed=9)
    print("exact value of A", round(six["values"](flat, six["RANDOM"], 1)["A"], 2))
    for honest in (True, False):
        v = {room: 0.0 for room in six["ROOMS"]}
        for _ in range(20_000):
            td(v, cut_run(flat, 10, honest), 0.01)
        print("clock after 10 moves,", "honest" if honest else "cut taken for an end", round(v["A"], 2))
