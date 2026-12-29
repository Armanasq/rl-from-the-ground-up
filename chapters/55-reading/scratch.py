"""Chapter 55: the numbers of a paper, recomputed.   python scratch.py

data/scores.json holds Tables 3 and 5 of van Hasselt, Guez and Silver (2016): for every game the scores of a random player, a human
and the agents, and the percentages of Tables 4 and 6 as they are printed. validate.py copied them out of the paper.
"""
import json
import math
from pathlib import Path

import numpy as np

here = Path(__file__).parent
TABLES = json.loads((here / "data/scores.json").read_text())


# ---------------------------------------------------------------- a percentage of a human
def normalised(score, random, human):
    """Equation (5) of the paper: 0 is a random player, 100 is the human."""
    return 100 * (score - random) / (human - random)


def wrong_rows(rows, formula, tolerance=0.011):
    """The games whose printed percentages do not follow from the printed scores."""
    wrong = []
    for game, row in rows.items():
        for score, printed in zip(row["scores"], row["printed"]):
            if score is not None and abs(formula(score, row["random"], row["human"]) - printed) > tolerance:
                wrong.append((game, score, printed, round(formula(score, row["random"], row["human"]), 2)))
    return wrong


def by_distance(score, random, human):
    """The same with the distance between human and random player, which is never negative."""
    return 100 * (score - random) / abs(human - random)


def table(rows, formula):
    """Games times agents, for the games that all agents played."""
    full = {g: r for g, r in rows.items() if None not in r["scores"]}
    return list(full), np.array([[formula(x, r["random"], r["human"]) for x in r["scores"]] for r in full.values()])


# ---------------------------------------------------------------- what carries a mean
def fewest(old, new):
    """How many games must be taken out, the largest gains first, until the mean of `new` is no longer higher."""
    gains = sorted((b - a for a, b in zip(old, new)), reverse=True)
    left = sum(gains)
    for k, gain in enumerate(gains):
        if left <= 0:
            return k
        left -= gain
    return len(gains)


def coin(wins, losses):
    """The chance that fair coins split at least as unevenly as this, in either direction."""
    n, k = wins + losses, max(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n)


# ---------------------------------------------------------------- Figure 2 of the paper, from its text alone
STATES = np.arange(-6, 7)
GRID = np.linspace(-6, 6, 10_001)


def estimates(truth, degree):
    """One polynomial for each of the 10 actions. Action i has not seen the states -6 + i and -5 + i."""
    curves = []
    for i in range(1, 11):
        seen = np.array([x for x in STATES if x not in (-6 + i, -5 + i)], float)
        curves.append(np.polyval(np.polyfit(seen, truth(seen), degree), GRID))
    return np.array(curves)


def two_errors(truth, degree):
    """Average error of the maximum, and of the second opinion from the action five places further."""
    q = estimates(truth, degree)
    best = q.argmax(0)
    second = np.where(best < 5, best + 5, best - 5)
    at = np.arange(len(GRID))
    return (q[best, at] - truth(GRID)).mean(), (q[second, at] - truth(GRID)).mean()


ROWS = {"sin(s), degree 6": (np.sin, 6), "2 exp(-s²), degree 6": (lambda s: 2 * np.exp(-s ** 2), 6), "2 exp(-s²), degree 9": (lambda s: 2 * np.exp(-s ** 2), 9)}


# ---------------------------------------------------------------- an attack on Theorem 1
def closest_call(actions, tries, rng):
    """Random errors that add up to 0. Returns the smallest ratio of their maximum to the bound sqrt(C / (m - 1))."""
    e = rng.standard_normal((tries, actions)) ** 3
    e -= e.mean(1, keepdims=True)
    return (e.max(1) / np.sqrt((e ** 2).mean(1) / (actions - 1))).min()


if __name__ == "__main__":
    for name, t in TABLES.items():
        print(name, "| rows that do not follow from the formula:", wrong_rows(t["rows"], normalised))
        for formula in (normalised, by_distance):
            games, p = table(t["rows"], formula)
            print(f"   {formula.__name__:12s} {len(games)} games, medians {np.median(p, 0).round(1)}, means {p.mean(0).round(1)}")
        old, new = p[:, 0], p[:, 1]
        better, worse = int((new > old).sum()), int((new < old).sum())
        print(f"   better in {better}, worse in {worse}, by coins {coin(better, worse):.2g}; without {fewest(old, new)} games the mean is no longer higher")
        print("   largest gains:", [(games[i], round(new[i] - old[i])) for i in np.argsort(old - new)[:6]])
    for name, (truth, degree) in ROWS.items():
        print(f"{name:22s} average error {two_errors(truth, degree)[0]:+.2f}, second opinion {two_errors(truth, degree)[1]:+.2f}")
    print("smallest maximum divided by the bound:", [round(float(closest_call(m, 200_000, np.random.default_rng(m))), 3) for m in (2, 3, 4, 18)])
