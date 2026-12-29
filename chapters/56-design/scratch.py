"""The code of chapter 56, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example
"""
import numpy as np

# ---------------------------------------------------------------- how many runs?
def runs_needed(spread, effect, power=0.8):
    """Runs per group, so that a true difference of this size is found with this probability."""
    reach = {0.5: 0.0, 0.8: 0.84, 0.9: 1.28}[power]
    return 2 * (1.96 + reach) ** 2 * (spread / effect) ** 2


def smallest_effect(spread, runs, power=0.8):
    """The same formula, solved for the difference."""
    reach = {0.5: 0.0, 0.8: 0.84, 0.9: 1.28}[power]
    return (1.96 + reach) * spread * np.sqrt(2 / runs)


def ratio(x, y):
    """The difference of the means in standard errors. The runs are the last axis."""
    error = np.sqrt((x.var(-1, ddof=1) + y.var(-1, ddof=1)) / x.shape[-1])
    return (x.mean(-1) - y.mean(-1)) / error


def limit(runs, rng, studies=200_000):
    """How far the ratio goes by chance: 95 % of all studies of two equal learners stay below."""
    x, y = rng.normal(size=(2, studies, runs))
    return np.quantile(np.abs(ratio(x, y)), 0.95)


def found(effect, spread, runs, rng, studies=20_000):
    """The share of studies that find the difference, and the mean difference in those that do."""
    x = rng.normal(effect, spread, (studies, runs))
    y = rng.normal(0, spread, (studies, runs))
    yes = np.abs(ratio(x, y)) > limit(runs, rng)
    return yes.mean(), (x.mean(1) - y.mean(1))[yes].mean()


# ---------------------------------------------------------------- looking after every run
def peeking(looks, rng, studies=4000):
    """Two equal learners. The share of studies that find something at the last look, and at any look."""
    x, y = rng.normal(size=(2, studies, looks[-1]))
    hit = np.array([np.abs(ratio(x[:, :n], y[:, :n])) > limit(n, rng, 50_000) for n in looks])
    return hit[-1].mean(), hit.any(0).mean()


# ---------------------------------------------------------------- the subject: many cars at once
GRIDS = np.arange(8)


def cars(runs, moves, alpha, shift, rng):
    """Sarsa with the tiles of chapter 13. Returns how often each car reached the goal.

    Grid g is shifted by g / 8 of a tile in position and by shift x g / 8 in speed.
    """
    w = np.zeros((3 * runs, 8 * 81))                     # three actions per run, 8 grids of 9 x 9 tiles
    every, slide = np.arange(runs), GRIDS * shift % 8 / 8

    def look(x, v):
        """The active tiles, the best action and its value."""
        row = (8 * (x + 1.2) / 1.7)[:, None] + GRIDS / 8
        column = (8 * (v + 0.07) / 0.14)[:, None] + slide
        tiles = GRIDS * 81 + 9 * row.astype(int) + column.astype(int)
        q = np.array([w[(3 * every + a)[:, None], tiles].sum(1) for a in range(3)])
        a = (q + 1e-9 * rng.random(q.shape)).argmax(0)   # ties by chance
        return tiles, a, q[a, every]

    x, v, goals = rng.uniform(-0.6, -0.4, runs), np.zeros(runs), np.zeros(runs, int)
    tiles, a, value = look(x, v)
    for _ in range(moves):
        v = np.clip(v + 0.001 * (a - 1) - 0.0025 * np.cos(3 * x), -0.07, 0.07)
        x = np.clip(x + v, -1.2, 0.5)
        v = np.where(x == -1.2, np.maximum(v, 0), v)
        over = x >= 0.5
        goals += over
        x = np.where(over, rng.uniform(-0.6, -0.4, runs), x)
        v = np.where(over, 0, v)
        new_tiles, new_a, new_value = look(x, v)
        error = -1 + np.where(over, 0, new_value) - value
        w[(3 * every + a)[:, None], tiles] += (alpha / 8 * error)[:, None]
        tiles, a = new_tiles, new_a
        value = w[(3 * every + a)[:, None], tiles].sum(1)
    return goals


# ---------------------------------------------------------------- the plan, written before the runs
PLAN = {
    "question": "Does the uneven shift (1, 3) of chapter 13 bring the car "
                "to the goal more often than the plain shift (1, 1)?",
    "measure": "goals in the first 20 000 moves of a run, exploration 0",
    "moves": 20_000,
    "smallest effect that matters": 2,
    "step sizes": [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6],
    "tuning runs": 10,
    "tuning seed": 1,
    "runs": 62,
    "report seed": 2,
}


def tune(shift, plan):
    """The same step sizes and the same number of runs for every method. Returns the best step size."""
    rng = np.random.default_rng([plan["tuning seed"], shift])
    means = [cars(plan["tuning runs"], plan["moves"], alpha, shift, rng).mean() for alpha in plan["step sizes"]]
    return plan["step sizes"][int(np.argmax(means))], means


def verdict(x, y, plan, rng):
    """The interval of the difference, and what the plan says about it."""
    gap, half = x.mean() - y.mean(), limit(len(x), rng) * np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / len(x))
    low, high, matters = gap - half, gap + half, plan["smallest effect that matters"]
    if low > 0 or high < 0:
        words = "a difference" + (", too small to matter" if -matters < low and high < matters else "")
    else:
        words = "no difference that matters" if -matters < low and high < matters else "undecided"
    return low, high, words


if __name__ == "__main__":
    rng = np.random.default_rng(56)
    print("runs needed, spread 15 and effect 10:", round(runs_needed(15, 10), 1))
    print("smallest effect with 5 runs, in spreads:", round(smallest_effect(1, 5), 2))
    print("limit for 5 runs", round(limit(5, rng), 2), "for 62 runs", round(limit(62, rng), 2))
    print("5 runs, effect of one spread: found in", np.round(found(1, 1, 5, rng), 2))
    print("equal learners, one look and a look after every run from 5 to 30:", np.round(peeking(range(5, 31), rng), 3))
    pilot = cars(10, PLAN["moves"], 0.8, 3, np.random.default_rng(0))
    print("pilot, ten runs:", sorted(pilot.tolist()), "spread", round(pilot.std(ddof=1), 2))
