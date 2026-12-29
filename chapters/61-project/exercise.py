"""Exercise 2 of chapter 61. Fill in the three functions, then run

    python exercise.py
"""
import sys


def answerable(spread, runs, matters):
    """Can a study with this many runs per method be expected to find the smallest difference that matters?

    Use the formula of chapter 56 with a power of 80 %. Return True or False.
    """
    raise NotImplementedError


def bad_later(bad, moment):
    """bad is a list with one list per run, and that holds True or False for each moment.

    Return two numbers: the share of runs that are bad at the last moment among those that are bad at `moment`,
    and the same share among those that are good at `moment`.
    """
    raise NotImplementedError


def hand_over(tables, share):
    """tables holds one dictionary per move, pair -> value. Return the mean of the last part of them.

    share is the part of the moves that counts, for example 0.25.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    T, F = True, False
    history = [{"go": 0.0, "stay": 1.0}] * 4 + [{"go": 2.0, "stay": 1.0}, {"go": 4.0, "stay": 1.0}, {"go": 1.0, "stay": 0.0}, {"go": 2.0, "stay": 1.0}]
    problems = []
    for name, arguments, want in (
            # 2.8 * 30 * sqrt(2 / 50) = 16.8
            ("answerable", (30, 50, 17), True), ("answerable", (30, 50, 16), False), ("answerable", (1, 2, 2.7), False),
            ("bad_later", ([[T, T], [T, F], [F, T], [F, F], [F, F], [F, F]], 0), (0.5, 0.25)),
            ("bad_later", ([[F, T, F], [F, T, F], [T, F, T]], 1), (0.0, 1.0)),
            ("hand_over", (history, 0.5), {"go": 2.25, "stay": 0.75}), ("hand_over", (history, 0.25), {"go": 1.5, "stay": 0.5})):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        pairs = zip(got, want) if isinstance(want, tuple) and not isinstance(got, str) else ((got[k], want[k]) for k in want) if isinstance(want, dict) and isinstance(got, dict) else [(got, want)]
        if any(isinstance(g, str) or abs(g - w) > 1e-9 for g, w in pairs):
            problems.append(f"{name}{arguments}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
