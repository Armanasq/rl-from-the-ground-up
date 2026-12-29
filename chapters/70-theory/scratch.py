"""The code of chapter 70, in the order of the text. Needs NumPy.

    python scratch.py

Part one compares two sockets, part two plans in the flat with a measured world, part three opens a lock.
"""
import runpy
from itertools import product
from math import ceil, comb, exp, log, sqrt
from pathlib import Path

import numpy as np

here = Path(__file__).parent
flat = runpy.run_path(str(here / "../20-policies/scratch.py"))["flat"]
GAMMA = 0.9


# ---------------------------------------------------------------- two sockets
def successes(n, p):
    """The chances of 0, 1, ..., n successes in n visits."""
    return np.array([comb(n, k) * p**k * (1 - p)**(n - k) for k in range(n + 1)])


def wrong(n, bad, good):
    """The chance to choose the worse socket after n visits to each, with a coin when both look equal."""
    b, g = successes(n, bad), successes(n, good)
    return sum(b[k] * (g[:k].sum() + g[k] / 2) for k in range(n + 1))


def wrong_at_most(n, bad, good):
    return exp(-n * (good - bad)**2)


def wrong_at_least(n, bad, good):
    overlap = sqrt(bad * good) + sqrt((1 - bad) * (1 - good))
    return overlap**(4 * n) / 4


def ucb_at_most(chances, visits):
    """A limit for the average regret of UCB with c = sqrt(2)."""
    gaps = max(chances) - np.array(chances)
    return sum(gap * (8 * log(visits) / gap**2 + 3.41) for gap in gaps if gap > 0)


# ---------------------------------------------------------------- a world with errors
def judge(P, R, plan):
    """The values of a plan, one move per room."""
    rooms = np.arange(8)
    step, pay = P[rooms, plan], (P * R).sum(axis=2)[rooms, plan]
    return np.linalg.solve(np.eye(8) - GAMMA * step[:, :8], pay)


def best_plan(P, R):
    v = np.zeros(8)
    for _ in range(300):
        q = (P * R).sum(axis=2) + GAMMA * P[:, :, :8] @ v
        v = q.max(axis=1)
    return q.argmax(axis=1)


def explain(P, P_wrong, R, plan):
    """Errors of single moves, and visits in the wrong world."""
    rooms = np.arange(8)
    after = R + GAMMA * np.append(judge(P, R, plan), [0, 0, 0])
    errors = ((P_wrong - P) * after).sum(axis=2)[rooms, plan]
    step = P_wrong[rooms, plan][:, :8]
    visits = np.linalg.inv(np.eye(8) - GAMMA * step)
    return errors, visits


def measured(P, tries, rng):
    """Try every move in every room and count where it leads."""
    counts = [[rng.multinomial(tries, P[s, a]) for a in range(4)]
              for s in range(8)]
    return np.array(counts) / tries


def tries_needed(loss, doubt):
    """Tries per move that the proof asks for."""
    allowed = loss * (1 - GAMMA) / 2
    questions = 2 * 8 * 4**8
    return ceil(20**2 * log(questions / doubt) / (2 * allowed**2))


# ---------------------------------------------------------------- a lock
def lock(code, slip=0.1):
    """P[door, button, next door]. The last place is the open lock."""
    n = len(code)
    P = np.zeros((n + 1, 2, n + 1))
    P[:n, :, 0] = 1
    P[n, :, n] = 1
    for door, button in enumerate(code):
        P[door, button] = 0
        P[door, button, door + 1] = 1 - slip
        P[door, button, 0] += slip
    return P


def value(P, plan=None):
    """The chance to open the lock. plan[presses made, door, button] holds chances, None takes the best button."""
    n = len(P) - 1
    v = np.eye(n + 1)[n]
    for h in reversed(range(2 * n)):
        q = P @ v
        v = q.max(axis=1) if plan is None else (q * plan[h]).sum(axis=1)
    return v[0]


def hopeful(P, bonus):
    """The best plan if every button is as good as the doubt allows. Equal buttons share the chance."""
    n = len(P) - 1
    v = np.eye(n + 1)[n]
    plan = np.zeros((2 * n, n + 1, 2))
    for h in reversed(range(2 * n)):
        q = np.minimum(1, P @ v + bonus)
        q[n] = 1
        v = q.max(axis=1)
        good = q >= v[:, None] - 1e-12
        plan[h] = good / good.sum(axis=1, keepdims=True)
    return plan, v[0]


def walk(P, plan, runs, counts, rng):
    """Many runs with the same plan. Counts what happened."""
    n, door = len(P) - 1, np.zeros(runs, int)
    for h in range(2 * n):
        button = (rng.random(runs) >= plan[h, door, 0]).astype(int)
        chances = P[door, button].cumsum(axis=1)
        new = (rng.random((runs, 1)) >= chances[:, :-1]).sum(axis=1)
        on = door < n
        np.add.at(counts, (door[on], button[on], new[on]), 1)
        door = new


def explore(P, runs, how, rng, watch=None, stop=0.9, doubt=0.05):
    """Plan, run, count, again. how: a factor for the bonus, or "draw".

    A new plan is made after every run at first, and later after every hundredth part of the runs so far.
    Returns the first run of each plan and the value of each plan.
    """
    n, best = len(P) - 1, value(P)
    counts, done, starts, values = np.zeros_like(P), 0, [], []
    log_term = log(2 * n * 2 * n * runs * 2 * n / doubt)
    while done < runs:
        tried = counts.sum(axis=2)
        seen = counts / np.maximum(tried, 1)[:, :, None]
        bonus = np.zeros((n + 1, 2))
        if how == "draw":
            seen = rng.gamma(counts + 1 / (n + 1))
            seen /= seen.sum(axis=2, keepdims=True)
        elif how > 0:
            bonus = how * np.sqrt(log_term / (2 * np.maximum(tried, 1)))
            bonus[tried == 0] = 1
        plan, hope = hopeful(seen, bonus)
        starts.append(done)
        values.append(value(P, plan))
        if watch:
            watch(done, tried, hope, values[-1])
        if stop and values[-1] >= stop * best:
            break
        batch = min(1 + done // 100, runs - done)
        walk(P, plan, batch, counts, rng)
        done += batch
    return np.array(starts), np.array(values)


if __name__ == "__main__":
    print("two sockets, 0.5 and 0.6, chance of the wrong choice after n visits to each")
    for n in (10, 29, 100, 400):
        print(f"  {n:4d}   at least {wrong_at_least(n, 0.5, 0.6):.4f}   exactly {wrong(n, 0.5, 0.6):.4f}   at most {wrong_at_most(n, 0.5, 0.6):.4f}")
    print(f"UCB on the sockets of chapter 03, regret after 1000 visits at most {ucb_at_most([0.8, 0.55, 0.35, 0.2], 1000):.0f}")

    (P, R), (P_wrong, _) = flat(), flat(slip=0.3)
    plan = best_plan(P, R)
    errors, visits = explain(P, P_wrong, R, plan)
    gap = judge(P_wrong, R, plan) - judge(P, R, plan)
    print(f"the plan for slip 0.2, room A: a slip of 0.3 changes its value by {gap[0]:.3f}, errors times visits give {visits[0] @ errors:.3f}")
    print(f"tries per move for a loss of at most 0.5 in 95 of 100 cases, by the proof: {tries_needed(0.5, 0.05):,}")
    rng = np.random.default_rng(0)
    for tries in (10, 50):
        losses = [(judge(P, R, plan) - judge(P, R, best_plan(measured(P, tries, rng), R))).max() for _ in range(200)]
        print(f"  measured with {tries} tries: 95 of 100 plans lose at most {np.quantile(losses, 0.95):.2f}")

    code = rng.integers(2, size=6)
    for name, how in (("no bonus", 0), ("bonus of the proof", 1), ("a tenth of it", 0.1), ("a drawn world", "draw")):
        print(f"  lock with 6 doors, {name}: the first good plan after {explore(lock(code), 3000, how, rng)[0][-1]} runs")
