"""Exercises of chapter 47. Fill in the functions, then run   python exercise.py"""
import sys
from math import isclose, log


def loss_and_slopes(better, worse):
    """For one pair with these two scores: the loss, its derivative for the score of the better answer, and for the worse one.

    It has to work for scores like 1000 and -1000 too.
    """
    raise NotImplementedError


def fit(wins, rounds=5000, rate=0.1):
    """Bradley-Terry scores. wins[i][j] is a list of lists and counts how often i was preferred to j. The first score is 0."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # a difference of ln 3 means 3 to 1, a chance of 3/4; far apart, the loss of the wrong order is the difference itself
    for name, call, want in (("loss_and_slopes", lambda: module.loss_and_slopes(log(3), 0.0), [log(4 / 3), -0.25, 0.25]), ("loss_and_slopes", lambda: module.loss_and_slopes(0.0, log(3)), [log(4), -0.75, 0.75]),
                       ("loss_and_slopes", lambda: module.loss_and_slopes(5.0, 5.0), [log(2), -0.5, 0.5]), ("loss_and_slopes", lambda: module.loss_and_slopes(-1000.0, 1000.0), [2000.0, -1.0, 1.0]), ("loss_and_slopes", lambda: module.loss_and_slopes(1000.0, -1000.0), [0.0, 0.0, 0.0]),
                       ("fit", lambda: module.fit([[0, 3, 0], [1, 0, 2], [0, 1, 0]]), [0.0, -log(3), -log(6)]), ("fit", lambda: module.fit([[0, 8, 2], [2, 0, 8], [8, 2, 0]]), [0.0, 0.0, 0.0])):
        try:
            got = list(call())
        except NotImplementedError:
            got = []
        except (OverflowError, ZeroDivisionError, ValueError) as error:
            got = [type(error).__name__]
        if len(got) != len(want) or not all(isinstance(g, (int, float)) and isclose(g, w, abs_tol=1e-6) for g, w in zip(got, want)):
            problems.append(f"{name}: got {got or 'nothing yet'}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
