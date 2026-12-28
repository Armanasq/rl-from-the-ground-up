"""Exercises of chapter 03. Fill in the two functions, then run   python exercise.py"""
import sys

import numpy as np


def optimistic(start, tried, average):
    """The score of every socket if each had `start` as one extra reward before its first visit.

    `tried` and `average` are arrays with one entry per socket. The result is an array of the same length.
    """
    raise NotImplementedError


def posterior(prior, charged, failed):
    """What is known about a socket whose chance is one of a few values.

    `prior` is {chance: probability}. Return the distribution after `charged` visits with 1 and `failed` visits with 0.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's two functions with answers worked out by hand."""
    problems = []
    for case, function, arguments, want in (
            ("start 1, no visits", "optimistic", (1, np.array([0, 0]), np.array([0.0, 0.0])), [1, 1]),
            ("start 1, 1 visit with 0 and 4 with average 0.5", "optimistic", (1, np.array([1, 4]), np.array([0.0, 0.5])), [0.5, 0.6]),
            ("0.8 or 0.2, one charge", "posterior", ({0.8: 0.5, 0.2: 0.5}, 1, 0), {0.8: 0.8, 0.2: 0.2}),
            ("0.8 or 0.2, one charge and one failure", "posterior", ({0.8: 0.5, 0.2: 0.5}, 1, 1), {0.8: 0.5, 0.2: 0.5}),
            ("0.5 or 1, three charges", "posterior", ({0.5: 0.5, 1.0: 0.5}, 3, 0), {0.5: 1 / 9, 1.0: 8 / 9})):
        try:
            got = getattr(module, function)(*arguments)
        except NotImplementedError:
            got = None
        near = got is not None and (all(abs(got[k] - want[k]) < 1e-9 for k in want) if isinstance(want, dict) else np.allclose(got, want))
        if not near:
            problems.append(f"{function}, {case}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Both functions are right.")
