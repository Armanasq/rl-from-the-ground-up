"""The code of chapter 57, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example
"""
import runpy
from pathlib import Path

import numpy as np

here = Path(__file__).parent
seven = runpy.run_path(str(here / "../07-solving/scratch.py"))
cliff = runpy.run_path(str(here / "../10-sarsa/scratch.py"))["Cliff"]()
Grid, MAP, MOVES = seven["Grid"], seven["MAP"], list(seven["MOVES"])
SIDES = seven["flat"]["SIDES"]


class SlipperyCliff:
    """The cliff of chapter 10. One move in five goes to a side."""

    rooms = cliff.states

    def table(self, room, action):
        out = {}
        for go, p in ((action, 0.8), (SIDES[action][0], 0.1), (SIDES[action][1], 0.1)):
            new, reward, over = cliff.move(room, go)
            key = ("goal" if over else new, reward)
            out[key] = out.get(key, 0) + p
        return out


# ---------------------------------------------------------------- the six tasks: world, start, number of moves
TASKS = {
    "flat": (Grid(MAP), "A", 1500),
    "corridor": (Grid(["s..........c"]), (0, 4), 1500),
    "yard": (Grid(["..........",
                   "......xx..",
                   "..s...xx.c",
                   "......xx..",
                   ".........."]), (2, 0), 1500),
    "landing": (Grid(["xxxxxxx",
                      "......c",
                      "......."]), (1, 0), 1000),
    "maze": (Grid(["....#...",
                   "###.#.#.",
                   "....#.#.",
                   ".####.#.",
                   "......#c"]), (0, 0), 4000),
    "cliff": (SlipperyCliff(), (3, 0), 2000),
}


# ---------------------------------------------------------------- one score for each run
def arrays(env, start):
    """The table of a world as arrays: next room, reward and probability of each outcome."""
    number = {room: i for i, room in enumerate(env.rooms)}
    shape = (len(number), 4, 3)                          # at most three outcomes per action
    new, reward, p = np.full(shape, len(number)), np.zeros(shape), np.zeros(shape)
    for room, i in number.items():
        for a, action in enumerate(MOVES):
            for k, ((there, r), chance) in enumerate(env.table(room, action).items()):
                new[i, a, k], reward[i, a, k], p[i, a, k] = number.get(there, len(number)), r, chance
    return new, reward, p, number[start]


def train(world, moves, runs, target, rng, alpha=0.5, epsilon=0.1, gamma=0.95):
    """Many independent runs side by side. Returns one Q-table per run."""
    new, reward, p, start = world
    upto, end, every = p.cumsum(2), len(new), np.arange(runs)
    q = np.zeros((runs, end + 1, 4))                     # the last row is the end, it stays 0

    def choose(s):
        best = (q[every, s] + 1e-9 * rng.random((runs, 4))).argmax(1)       # ties by chance
        return np.where(rng.random(runs) < epsilon, rng.integers(4, size=runs), best)

    s = np.full(runs, start)
    a = choose(s)
    for _ in range(moves):
        k = (rng.random(runs)[:, None] >= upto[s, a, :2]).sum(1)
        s2 = new[s, a, k]
        a2 = choose(s2)
        value = q[every, s2, a2] if target == "sarsa" else q[every, s2].max(1)
        q[every, s, a] += alpha * (reward[s, a, k] + gamma * value - q[every, s, a])
        over = s2 == end
        s = np.where(over, start, s2)
        a = np.where(over, choose(s), a2) if target == "sarsa" else choose(s)
    return q[:, :end]


def worth(world, policy, gamma=0.95):
    """The exact value of the start. policy[room, action] is a probability."""
    new, reward, p, start = world
    n = len(new)
    P = np.zeros((n, n + 1))
    for room in range(n):
        for a in range(4):
            np.add.at(P[room], new[room, a], policy[room, a] * p[room, a])
    r = (policy * (p * reward).sum(2)).sum(1)
    return np.linalg.solve(np.eye(n) - gamma * P[:, :n], r)[start]


def best_policy(world, gamma=0.95):
    """Value iteration, as in chapter 07."""
    new, reward, p, _ = world
    v = np.zeros(len(new) + 1)
    for _ in range(1000):
        v[:-1] = (p * (reward + gamma * v[new])).sum(2).max(1)
    return np.eye(4)[(p * (reward + gamma * v[new])).sum(2).argmax(1)]


def scores(world, tables):
    """0 is a robot that moves at random, 1 is the best policy of the world."""
    low = worth(world, np.full((len(world[0]), 4), 0.25))
    high = worth(world, best_policy(world))
    policies, which = np.unique(tables.argmax(2), axis=0, return_inverse=True)
    values = np.array([worth(world, np.eye(4)[one]) for one in policies])
    return (values[which.ravel()] - low) / (high - low)


# ---------------------------------------------------------------- the t interval
def multiplier(n, level=0.95):
    """How many standard errors to go to each side when there are n runs."""
    angle = np.linspace(0, np.pi / 2, 200_001)           # t = sqrt(n - 1) tan(angle)
    density = np.cos(angle) ** (n - 2)
    area = np.concatenate([[0], np.cumsum((density[1:] + density[:-1]) / 2)])
    return np.sqrt(n - 1) * np.tan(np.interp(level, area / area[-1], angle))


def t_interval(x):
    """Lower and upper end. The runs are the last axis of x."""
    n = x.shape[-1]
    half = multiplier(n) * x.std(-1, ddof=1) / np.sqrt(n)
    return x.mean(-1) - half, x.mean(-1) + half


# ---------------------------------------------------------------- the bootstrap
def mean(x):
    """One number for a table of scores with a row per task and a column per run."""
    return x.mean((-2, -1))


def median(x):
    return np.median(x.reshape(*x.shape[:-2], -1), -1)


def iqm(x):
    """The mean of the middle half of all runs of all tasks."""
    x = np.sort(x.reshape(*x.shape[:-2], -1), -1)
    cut = x.shape[-1] // 4
    return x[..., cut:x.shape[-1] - cut].mean(-1)


def bootstrap(x, average, rng, resamples=2000):
    """Draw the runs of each task again, with replacement, and see how the average moves."""
    pick = rng.integers(x.shape[-1], size=(resamples, *x.shape))
    again = average(np.take_along_axis(x[None], pick, -1))
    return np.percentile(again, [2.5, 97.5], axis=0)


# ---------------------------------------------------------------- more than one number
def profile(x, levels):
    """The share of runs above each level."""
    return np.array([(x > level).mean() for level in levels])


def improvement(x, y):
    """The chance that a run of x beats a run of y on the same task. A draw counts half."""
    wins = [(a[:, None] > b).mean() + (a[:, None] == b).mean() / 2 for a, b in zip(x, y)]
    return np.mean(wins)


# ---------------------------------------------------------------- the best of k, and many comparisons
def best_of(x, k):
    """The expected maximum of k runs, if each value of x is equally likely."""
    x, n = np.sort(x), len(x)
    upto = (np.arange(n + 1) / n) ** k
    return (x * np.diff(upto)).sum()


def gap_interval(x, y, comparisons=1):
    """An interval for the difference of the means, for as many runs in x as in y."""
    n = x.shape[-1]
    error = np.sqrt((x.var(-1, ddof=1) + y.var(-1, ddof=1)) / n)
    half = multiplier(2 * n - 1, 1 - 0.05 / comparisons) * error
    gap = x.mean(-1) - y.mean(-1)
    return gap - half, gap + half


def compare(runs, rng):
    """Fresh runs of both learners on the six tasks: a table of scores for each."""
    result = {"q-learning": [], "sarsa": []}
    for learner, table in result.items():
        for env, start, moves in TASKS.values():
            world = arrays(env, start)
            table.append(scores(world, train(world, moves, runs, learner, rng)))
    return {learner: np.array(table) for learner, table in result.items()}


if __name__ == "__main__":
    five = np.array([0.90, 0.96, 0.40, 0.99, 0.95])
    print("multipliers", {n: round(float(multiplier(n)), 3) for n in (3, 5, 10, 30)})
    print("mean", five.mean(), "t interval", np.round(t_interval(five), 3))

    rng = np.random.default_rng(57)
    print("bootstrap", np.round(bootstrap(five[None], mean, rng), 3))
    results = compare(10, rng)
    for learner, table in results.items():
        for average in (mean, median, iqm):
            low, high = bootstrap(table, average, rng)
            print(f"{learner:10s} {average.__name__:6s} {average(table):.3f} from {low:.3f} to {high:.3f}")
    print("chance that a run of Q-learning wins", round(improvement(results["q-learning"], results["sarsa"]), 3))
