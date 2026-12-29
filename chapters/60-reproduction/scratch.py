"""The code of chapter 60, in the order of the text. Needs NumPy.

    python scratch.py            # runs every example
"""
import numpy as np

LAMBDAS = (0, 0.1, 0.3, 0.5, 0.7, 0.9, 1)
IDEAL = np.arange(1, 6) / 6                              # chance to end on the right, for B, C, D, E and F


# ---------------------------------------------------------------- the walks
def walks(n, rng):
    """n random walks from D. A is 0, B to F are 1 to 5, G is 6. One row per walk, the last state repeated."""
    at, path = np.full(n, 3), [np.full(n, 3)]
    while ((at > 0) & (at < 6)).any():
        at = np.where((at > 0) & (at < 6), at + rng.choice((-1, 1), n), at)
        path.append(at)
    return np.array(path).T


# ---------------------------------------------------------------- equation (4) of the paper for whole walks
def tables(path, lam):
    """One table per walk, 5 x 7. The change of the weights by the walk is alpha * table @ predictions."""
    n = len(path)
    table, trace = np.zeros((n, 7, 7)), np.zeros((n, 7))
    for now, new in zip(path.T, path.T[1:]):
        on = np.flatnonzero((now > 0) & (now < 6))       # the walks that are still under way
        trace[on] *= lam
        trace[on, now[on]] += 1
        table[on, :, new[on]] += trace[on]
        table[on, :, now[on]] -= trace[on]
    return table[:, 1:6]


def settled(table, start=0.5):
    """The weights that a table no longer changes: table @ (0, w, 1) = 0."""
    left, right = -table[..., 1:6], table[..., 6:]
    never = np.eye(5) * (np.diagonal(left, axis1=-2, axis2=-1) == 0)[..., None]     # states without a visit
    return np.linalg.solve(left + never, right + start * never.sum(-1, keepdims=True))[..., 0]


def error(w):
    """Root of the mean square over the five states."""
    return np.sqrt(((w - IDEAL) ** 2).mean(-1))


# ---------------------------------------------------------------- the two experiments
def repeated(table):
    """First experiment: the walks of a set are shown again and again. table is (sets, walks, 5, 7)."""
    return error(settled(table.sum(1)))


ALPHAS = np.arange(13) * 0.05


def once(table, alphas=ALPHAS, measure=error):
    """Second experiment: each walk is shown once, and the weights change after each walk. One column per alpha."""
    w = np.full((len(table), len(alphas), 5), 0.5)
    for walk in range(table.shape[1]):
        ends = np.zeros((*w.shape[:2], 1))
        predictions = np.concatenate([ends, w, ends + 1], 2)              # A is worth 0 and G is worth 1
        w = w + alphas[:, None] * np.einsum("sij,saj->sai", table[:, walk], predictions)
    return measure(w)


def best(errors):
    """Figure 5: the mean over the training sets at the best alpha. The last axes are sets and alphas."""
    return errors.mean(-2).min(-1)


# ---------------------------------------------------------------- reading a value from a printed figure
def read_off(pixel, ticks):
    """ticks is a list of (pixel, value). A straight line through all of them turns a pixel into a value."""
    slope, start = np.polyfit(*np.array(ticks).T, 1)
    return start + slope * np.asarray(pixel)


# ---------------------------------------------------------------- does the published number look like one of ours?
def agrees(published, ours, reading, level=0.975):
    """ours holds the same number from many repeated studies. The middle part of them, widened by the reading error."""
    low, high = np.quantile(ours, [(1 - level) / 2, (1 + level) / 2])
    return low - reading <= published <= high + reading, low, high


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True, linewidth=120)
    print("the table of the walk D C D E F G for lambda 0.5\n", tables(np.array([[3, 2, 3, 4, 5, 6]]), 0.5)[0])
    print("the first dot of figure 4:", read_off(828.0, [(962.5, 0.1), (861.0, 0.2), (761.5, 0.3)]), "by hand", error(np.full(5, 0.5)))
    rng = np.random.default_rng(60)
    paths = walks(100 * 10, rng)
    print("one study, repeated presentation:", np.array([repeated(tables(paths, lam).reshape(100, 10, 5, 7)).mean() for lam in LAMBDAS]))
    print("one study, one presentation     :", np.array([best(once(tables(paths, lam).reshape(100, 10, 5, 7))) for lam in LAMBDAS]))
