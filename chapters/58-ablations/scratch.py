"""The code of chapter 58, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example
"""
import itertools
import runpy
from pathlib import Path

import numpy as np

here = Path(__file__).parent
before = runpy.run_path(str(here / "../57-statistics/scratch.py"))
TASKS, arrays, scores = before["TASKS"], before["arrays"], before["scores"]


# ---------------------------------------------------------------- a learner with parts that can be switched
def train(world, moves, runs, rng, alpha=0.1, fall=0.0, epsilon=0.1, expected=0.0, gamma=0.95):
    """Q-learning, many runs side by side. Every setting is one number, or one number per run.

    fall      the step size for the N-th visit of a pair is alpha / N ** fall
    expected  1 takes the target of Expected Sarsa, 0 that of Q-learning
    """
    new, reward, p, start = world
    alpha, fall, epsilon, expected = (np.broadcast_to(np.asarray(x, float), runs) for x in (alpha, fall, epsilon, expected))
    upto, end, every = p.cumsum(2), len(new), np.arange(runs)
    q, visits = np.zeros((runs, end + 1, 4)), np.zeros((runs, end + 1, 4))
    s = np.full(runs, start)
    for _ in range(moves):
        best = (q[every, s] + 1e-9 * rng.random((runs, 4))).argmax(1)
        a = np.where(rng.random(runs) < epsilon, rng.integers(4, size=runs), best)
        k = (rng.random(runs)[:, None] >= upto[s, a, :2]).sum(1)
        s2 = new[s, a, k]
        mix = expected * epsilon                         # chance of a random move, if the target counts it
        value = (1 - mix) * q[every, s2].max(1) + mix * q[every, s2].mean(1)
        visits[every, s, a] += 1
        step = alpha / visits[every, s, a] ** fall
        q[every, s, a] += step * (reward[s, a, k] + gamma * value - q[every, s, a])
        s = np.where(s2 == end, start, s2)
    return q[:, :end]


# ---------------------------------------------------------------- all combinations of the parts
PARTS = {
    "big step": {"alpha": (0.1, 1.0)},
    "falling step": {"fall": (0.0, 0.5)},
    "exploration": {"epsilon": (0.0, 0.1)},
    "expected target": {"expected": (0.0, 1.0)},
}


def settings(on):
    """on is a tuple with 0 or 1 for each part."""
    return {name: values[switch] for part, switch in zip(PARTS.values(), on) for name, values in part.items()}


def factorial(task, runs, rng):
    """The scores of every combination of the parts."""
    env, start, moves = TASKS[task]
    world = arrays(env, start)
    return {on: scores(world, train(world, moves, runs, rng, **settings(on)))
            for on in itertools.product((0, 1), repeat=len(PARTS))}


def effect(means, part):
    """The mean of all combinations with the part, minus the mean of all without it."""
    return np.mean([m for on, m in means.items() if on[part]]) - np.mean([m for on, m in means.items() if not on[part]])


def interaction(means, one, two):
    """How much more the first part brings when the second is there."""
    with_two = {on: m for on, m in means.items() if on[two]}
    without = {on: m for on, m in means.items() if not on[two]}
    return effect(with_two, one) - effect(without, one)


# ---------------------------------------------------------------- tuning with a budget
METHODS = {"constant": ("alpha",), "falling": ("alpha", "fall"), "flexible": ("alpha", "fall", "epsilon")}


def draw_settings(method, count, rng):
    """Random settings, from the same ranges for every method. What a method does not have stays as it was."""
    ranges = {"alpha": np.exp(rng.uniform(np.log(0.01), 0, count)),        # 0.01 to 1, evenly on a logarithmic scale
              "fall": rng.uniform(0, 1, count),
              "epsilon": np.exp(rng.uniform(np.log(0.01), 0, count))}
    return {name: ranges[name] for name in METHODS[method]}


def tuning_session(tuned, fresh, budget, rng, sessions=1):
    """Try some settings, keep the one with the best tuning score.

    tuned[i] is the mean score of setting i in the tuning runs, fresh[i] in many new runs.
    Returns the score of the winner as seen while tuning, and as it is.
    """
    tried = rng.integers(len(tuned), size=(sessions, budget))
    winner = tried[np.arange(sessions), tuned[tried].argmax(1)]
    return tuned[winner].mean(), fresh[winner].mean()


if __name__ == "__main__":
    rng = np.random.default_rng(58)
    cells = factorial("landing", 200, rng)
    means = {on: x.mean() for on, x in cells.items()}
    for on, m in means.items():
        print(on, f"{m:6.3f}")
    print({name: round(effect(means, i), 3) for i, name in enumerate(PARTS)})
    print("interaction of the first two", round(interaction(means, 0, 1), 3))
