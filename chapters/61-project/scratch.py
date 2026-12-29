"""The code of chapter 61, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example
"""
import json
import runpy
from pathlib import Path

import numpy as np

here = Path(__file__).parent
before = runpy.run_path(str(here / "../57-statistics/scratch.py"))
TASKS, arrays, scores = before["TASKS"], before["arrays"], before["scores"]
smallest_effect = runpy.run_path(str(here / "../56-design/scratch.py"))["smallest_effect"]
WORLDS = {name: arrays(env, start) for name, (env, start, _) in TASKS.items()}
MOVES = {name: moves for name, (_, _, moves) in TASKS.items()}
PLAN = json.loads((here / "plan.json").read_text())


# ---------------------------------------------------------------- the four learners
def train(world, moves, runs, rng, alpha, learner="last", tail=0.25, epsilon=0.1, gamma=0.95, watch=None):
    """Q-learning, many runs side by side. Returns the table that each run hands over.

    watch    a function that is called with the number of moves so far and the tables
    """
    new, reward, p, start = world
    upto, end, every = p.cumsum(2), len(new), np.arange(runs)
    q, visits, total = np.zeros((3, runs, end + 1, 4))
    s, late = np.full(runs, start), moves - int(tail * moves)           # the last quarter begins at move `late`
    for t in range(moves):
        best = (q[every, s] + 1e-9 * rng.random((runs, 4))).argmax(1)
        a = np.where(rng.random(runs) < epsilon, rng.integers(4, size=runs), best)
        k = (rng.random(runs)[:, None] >= upto[s, a, :2]).sum(1)
        s2, r = new[s, a, k], reward[s, a, k]
        step = alpha
        if learner == "falling":
            visits[every, s, a] += 1
            step = np.minimum(1, alpha / np.sqrt(visits[every, s, a]))
        if learner == "cooled" and t >= late:
            step = alpha * (moves - t) / (moves - late)
        q[every, s, a] += step * (r + gamma * q[every, s2].max(1) - q[every, s, a])
        if learner == "averaged" and t >= late:
            total += q
        s = np.where(s2 == end, start, s2)
        if watch:
            watch(t + 1, q[:, :end])
    return (total / (moves - late) if learner == "averaged" else q)[:, :end]


# ---------------------------------------------------------------- the plan, carried out
def measure(learner, setting, runs, seed):
    """The scores of one learner, a row per task and a column per run. Every learner and task has its own random numbers."""
    number = list(PLAN["learners"]).index(learner)
    return np.array([scores(world, train(world, MOVES[task], runs, np.random.default_rng([seed, number, i]), setting, learner))
                     for i, (task, world) in enumerate(WORLDS.items())])


def compare(a, b, limit, reach=2.24):
    """Difference of the means over the tasks, its interval, and the verdict of chapter 56."""
    error = np.sqrt(((a.var(1, ddof=1) + b.var(1, ddof=1)) / a.shape[1]).sum()) / len(a)
    difference = a.mean() - b.mean()
    low, high = difference - reach * error, difference + reach * error
    small = -limit < low and high < limit
    if low > 0 or high < 0:
        return difference, low, high, "a difference, too small to matter" if small else "a difference"
    return difference, low, high, "no difference that matters" if small else "undecided"


if __name__ == "__main__":
    # Splitting on the pole: the spread of single runs is 43 poles moves, 34 pairs fit into the budget
    print("smallest effect on the pole:", round(smallest_effect(43, 34), 1), "moves")
    flat = WORLDS["flat"]
    for learner, setting in (("last", 0.5), ("averaged", 0.5), ("cooled", 0.5), ("falling", 1.5)):
        x = scores(flat, train(flat, MOVES["flat"], 100, np.random.default_rng(0), setting, learner))
        print(f"{learner:9} step size {setting}, 100 runs in the flat: mean {x.mean():.2f}, {np.mean(x < 0.5):.0%} below 0.5")
    print(compare(np.array([[1.0, 0.9, 0.95, 1.0]]), np.array([[0.2, 0.3, 0.1, 0.2]]), 0.02))
