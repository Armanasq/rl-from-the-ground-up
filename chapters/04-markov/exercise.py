"""Exercises of chapter 04. Fill in the two functions, then run   python exercise.py"""
import sys

import numpy as np


def ever(P, start, goal):
    """The probability that a chain with matrix P, started in `start`, is ever in `goal`.

    P has a row for every place. Places that nobody leaves have a 1 on the diagonal, and every walk ends in one of them.
    Hint: turn `goal` into a place that nobody leaves. What is then left to compute?
    """
    raise NotImplementedError


def fit(episodes, places):
    """Estimate a transition matrix from episodes, each a list of places such as ["E", "H", "c"].

    Entry [i, j] is the share of departures from places[i] that led to places[j]. Rows without a departure stay 0.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's two functions with answers worked out by hand."""
    #          E    H    x    c        the two rooms of the text: start in E or H, end on the stairs or at the charger
    P = np.array([[0.1, 0.8, 0.1, 0.0], [0.1, 0.1, 0.0, 0.8], [0, 0, 1, 0], [0, 0, 0, 1.0]])
    problems = []
    for case, function, arguments, want in (
            ("from H, ever in E", "ever", (P, 1, 0), 1 / 9),                    # leave H for E with 0.1 or for c with 0.8
            ("from E, ever in H", "ever", (P, 0, 1), 8 / 9),
            ("from E, ever on the stairs", "ever", (P, 0, 2), 9 / 73),
            ("two episodes", "fit", ([["E", "H", "c"], ["E", "E", "x"]], "EHxc"), [[1 / 3, 1 / 3, 1 / 3, 0], [0, 0, 0, 1], [0] * 4, [0] * 4])):
        try:
            got = getattr(module, function)(*arguments)
        except NotImplementedError:
            got = None
        if got is None or np.shape(got) != np.shape(want) or not np.allclose(got, want):
            problems.append(f"{function}, {case}: got {'nothing yet' if got is None else got}, expected {np.round(want, 4).tolist()}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Both functions are right.")
