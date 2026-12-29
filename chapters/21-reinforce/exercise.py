"""Exercises of chapter 21. Fill in the functions, then run   python exercise.py"""
import sys


def weights(states, rewards, b, gamma):
    """The weight of every step of a run: its return to go, minus the baseline of the state it was in.

    states and rewards are lists of the same length, b is a dictionary {state: baseline}.
    """
    raise NotImplementedError


def others_average(totals):
    """A baseline for each run of a batch: the average total of the other runs, without its own."""
    raise NotImplementedError


def best_baseline(p, q):
    """The baseline with the least noise for a single decision, where action a has probability p[a] and pays q[a].

    It is an average of the payments in which action a has the weight p[a] times the squared length of the slope of ln p[a].
    The slope has the entry 1 - p[a] for the action itself and -p[b] for every other action b.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    tidy = lambda x: [round(v, 9) for v in x] if isinstance(x, (list, tuple)) else round(x, 9)
    # squared lengths 2 x 0.75^2 = 1.125 and 2 x 0.25^2 = 0.125, weights 0.28125 and 0.09375, so (2.8125 + 1.03125) / 0.375
    for name, call, want in (("weights", lambda: module.weights(["A", "D", "F"], [-1, -1, 10], {"A": 2, "D": 3, "F": 9}, 1), [6, 6, 1]),
                             ("weights", lambda: module.weights(["A", "A"], [0, 8], {"A": 1}, 0.5), [3, 7]),
                             ("others_average", lambda: module.others_average([3, 5, 10]), [7.5, 6.5, 4]),
                             ("best_baseline", lambda: module.best_baseline([0.5, 0.5], [10, 11]), 10.5), ("best_baseline", lambda: module.best_baseline([0.25, 0.75], [10, 11]), 10.25)):
        try:
            got = tidy(call())
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
