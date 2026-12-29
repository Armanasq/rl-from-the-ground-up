"""The code of chapter 66, in the order of the text. Needs NumPy and PyTorch.

    python scratch.py            # runs every example

A game is a table. The rows are the choices of the first player, the columns those of the second.
"""
from itertools import combinations, permutations, product

import numpy as np
import torch

CAT = np.array([[-1., 2], [1, -1]])          # what the robot gets: its door is the row, the cat's door the column


def table_game(lift=8.0):
    """Two robots choose lift, sweep or dust. Both get the same pay."""
    T = np.zeros((3, 3))
    T[0, :] = T[:, 0] = -12
    T[0, 0] = lift
    return T


def softmax(h):
    e = np.exp(h - h.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


# ---------------------------------------------------------------- the solution of a game against each other
def solve_game(A):
    """Both mixed plans and the value. A[i, j] is what the row player gets and the column player pays."""
    rows, columns = A.shape
    for size in range(1, min(A.shape) + 1):
        for use_r, use_c in product(combinations(range(rows), size), combinations(range(columns), size)):
            B = A[np.ix_(use_r, use_c)]
            one = np.ones((size, 1))
            last = np.r_[np.zeros(size), 1]
            # every used choice of the other side pays the same, v
            try:
                *p, v = np.linalg.solve(np.block([[B.T, -one], [one.T, 0]]), last)
                *q, v = np.linalg.solve(np.block([[B, -one], [one.T, 0]]), last)
            except np.linalg.LinAlgError:
                continue
            x, y = np.zeros(rows), np.zeros(columns)
            x[list(use_r)], y[list(use_c)] = p, q
            if min(*p, *q) >= -1e-9 and (A @ y).max() <= v + 1e-9 and (x @ A).min() >= v - 1e-9:
                return x, y, v


def gap(A, x, y):
    """How much the two players could win together by a best answer to the other. It is 0 at an equilibrium."""
    return (A @ y).max() - (x @ A).min()


# ---------------------------------------------------------------- two learners in one world
def duel(A, x, y, step, rounds, look_ahead=False):
    """Both climb their own slope at the same time. Returns the plans of all rounds."""
    hx, hy = np.log(x), np.log(y)
    old_x, old_y = 0, 0
    path = []
    for _ in range(rounds):
        x, y = softmax(hx), softmax(hy)
        path.append((x, y))
        gain_x, gain_y = A @ y, -x @ A
        hx = hx + step * gain_x
        hy = hy + step * gain_y
        if look_ahead:                                   # the exercise: count the latest change of the gains twice
            hx, hy = hx + step * (gain_x - old_x), hy + step * (gain_y - old_y)
            old_x, old_y = gain_x, gain_y
    return path


def chase(A, rounds, against="latest"):
    """Self-play with best answers, to the latest opponent or to the average of all opponents so far."""
    i, j = 0, 0
    seen_x, seen_y, path = np.zeros(len(A)), np.zeros(A.shape[1]), []
    for _ in range(rounds):
        path.append((i, j))
        if against == "latest":
            seen_x, seen_y = np.zeros(len(A)), np.zeros(A.shape[1])
        seen_x[i] += 1
        seen_y[j] += 1
        i, j = (A @ seen_y).argmax(), (seen_x @ A).argmin()
    return path


# ---------------------------------------------------------------- two learners with the same goal
def climb(T, x, y, step=0.1, rounds=2000):
    """Independent learners with exact slopes: each one climbs, as if the other belonged to the world."""
    hx, hy = np.log(x), np.log(y)
    for _ in range(rounds):
        x, y = softmax(hx), softmax(hy)
        gain_x, gain_y = T @ y, x @ T
        hx = hx + step * x * (gain_x - x @ gain_x)
        hy = hy + step * y * (gain_y - y @ gain_y)
    return softmax(hx), softmax(hy)


def sum_fit(T):
    """The sum of a number for each row and a number for each column that is nearest to the table."""
    return T.mean(axis=1, keepdims=True) + T.mean(axis=0) - T.mean()


def rising_fit(T):
    """The nearest table that rises along some order of the rows and some order of the columns."""
    n = len(T)
    stairs = [c for c in product(range(n + 1), repeat=n) if list(c) == sorted(c, reverse=True)]
    low = np.array([[[j < c[i] for j in range(n)] for i in range(n)] for c in stairs])   # all lower left corners
    best = (np.inf,)
    for rows, columns in product(permutations(range(n)), repeat=2):
        t = T[np.ix_(rows, columns)]
        mean = np.array([[t[a & ~b].mean() if (a & ~b).any() else np.nan for b in low] for a in low])
        fit = np.empty((n, n))
        for i, j in np.ndindex(n, n):
            fit[i, j] = np.nanmax(np.nanmin(mean[low[:, i, j]][:, ~low[:, i, j]], axis=0))
        error = ((fit - t) ** 2).sum()
        if error < best[0] - 1e-9:
            back = np.empty((n, n))
            back[np.ix_(rows, columns)] = fit
            best = error, back
    return best[1]


def qmix(T, learners, steps=3000, seed=0, weight=1.0, spread=0.1, width=32, rate=0.01):
    """QMIX for one table, many learners at once. Returns the fitted tables. `weight` counts the entries that are too high."""
    dice = torch.Generator().manual_seed(seed)
    draw = lambda *shape, s=width ** -0.5: (s * torch.randn(learners, *shape, generator=dice)).requires_grad_()
    n, target = len(T), torch.tensor(T, dtype=torch.float32).ravel()
    own = draw(2, n, s=spread)                           # a number for every choice of each robot
    W1, b1, W2, b2 = draw(2, width), draw(1, width), draw(width, 1), draw(1, 1)
    optimiser = torch.optim.Adam([own, W1, b1, W2, b2], rate)
    i, j = torch.arange(n * n) // n, torch.arange(n * n) % n
    for _ in range(steps):
        pair = torch.stack([own[:, 0, i], own[:, 1, j]], dim=2)
        hidden = torch.nn.functional.elu(pair @ W1.abs() + b1)
        # no weight is negative, so it rises with both numbers
        total = (hidden @ W2.abs() + b2)[:, :, 0]
        count = torch.where(total < target, 1.0, weight)
        loss = (count * (total - target) ** 2).sum()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    return total.detach().numpy().reshape(learners, n, n)


# ---------------------------------------------------------------- what a judge may know
def judges(go=0.5):
    """Two robots, one charger. Average and variance of the first robot's slope for five signals, by listing all cases.

    Each robot has a low battery with probability 1/2 and sees only its own. It drives to the charger with probability `go`.
    """
    def pay(low1, low2, go1, go2):
        if go1 and go2:
            return -2
        return go1 * (1 + 3 * low1) + go2 * (1 + 3 * low2)

    cases = [(c, 0.25 * (go if c[2] else 1 - go) * (go if c[3] else 1 - go)) for c in product((0, 1), repeat=4)]

    def average(*known):
        """The average pay of all cases that agree in the places `known`."""
        def f(case):
            same = [(p, pay(*c)) for c, p in cases if all(c[k] == case[k] for k in known)]
            return sum(p * r for p, r in same) / sum(p for p, _ in same)
        return f

    r = lambda case: pay(*case)
    own, all_, all_but = average(0), average(0, 1), average(0, 1, 3)
    signals = {"pay": r, "pay - own judge": lambda c: r(c) - own(c), "pay - judge of the room": lambda c: r(c) - all_(c),
               "pay - judge who knows the other's move": lambda c: r(c) - all_but(c), "own judge of the move": lambda c: average(0, 2)(c) - own(c)}
    result = {}
    for name, signal in signals.items():
        slope = [(p, c[0], (c[2] - go) * signal(c)) for c, p in cases]
        mean = [sum(p * s for p, low, s in slope if low == k) / 0.5 for k in (0, 1)]
        result[name] = mean, sum(p * (s - mean[low]) ** 2 for p, low, s in slope)
    return result


if __name__ == "__main__":
    np.set_printoptions(precision=2, suppress=True)
    x, y, v = solve_game(CAT)
    print("cat and robot: robot left", x[0].round(3), "cat left", y[0].round(3), "value", round(v, 3))
    print("a room before it:", solve_game(np.array([[-1, v], [v, -1]]))[2].round(3))
    start = np.array([0.5, 0.5]), np.array([0.5, 0.5])
    for step in (0.1, 0.3, 1.0):
        path = duel(CAT, *start, step, 2000)
        mean = [np.mean([p[k] for p in path], axis=0) for k in (0, 1)]
        print(f"step {step}: last plans {path[-1][0][0]:.3f} {path[-1][1][0]:.3f}, gap {gap(CAT, *path[-1]):.3f}; averages {mean[0][0]:.3f} {mean[1][0]:.3f}, gap {gap(CAT, *mean):.4f}")
    print("looking ahead:", duel(CAT, *start, 0.3, 2000, look_ahead=True)[-1])
    for against in ("latest", "average"):
        path = chase(CAT, 1000, against)
        mean = np.bincount([i for i, _ in path]) / 1000, np.bincount([j for _, j in path]) / 1000
        print("best answers to the", against, path[:9], "averages", *mean, "gap", round(gap(CAT, *mean), 3))
    T = table_game()
    third = np.full(3, 1 / 3)
    print("independent robots from equal chances:", *climb(T, third, third))
    print("sum:\n", sum_fit(T), "\nbest rising table:\n", rising_fit(T), ((rising_fit(T) - T) ** 2).sum())
    for weight in (1, 0.1):
        fits = qmix(T, 4, steps=1500, weight=weight)
        print("QMIX, weight", weight, "\n", fits[0], "errors", ((fits - T) ** 2).sum(axis=(1, 2)))
    for name, (mean, variance) in judges().items():
        print(f"{name:40s} slopes {mean[0]:.3f} {mean[1]:.3f}  variance {variance:.3f}")
