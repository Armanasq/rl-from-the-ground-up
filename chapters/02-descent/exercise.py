"""Exercises of chapter 02. Fill in the two functions, then run   python exercise.py"""
import sys

import numpy as np


def momentum(w, gradient, step_size, keep, steps):
    """Gradient descent that remembers its last move.

    Each step is `keep` times the last step, minus step_size times the gradient at w. The first "last step" is 0.
    Return the final w.
    """
    raise NotImplementedError


def huber_gradient(w, X, y, limit):
    """The gradient of a loss that is less impressed by outliers.

    As line_gradient, but every error X @ w - y is first cut to the range from -limit to limit.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's two functions with answers worked out by hand."""
    X, y = np.array([[1.0, 1.0], [1.0, 2.0]]), np.array([10.0, 9.0])
    problems = []
    for case, function, arguments, want in (
            ("slope w from 1, step 0.5, keep 0.5, 1 step", "momentum", (1.0, lambda w: w, 0.5, 0.5, 1), 0.5),
            ("the same, 3 steps", "momentum", (1.0, lambda w: w, 0.5, 0.5, 3), -0.25),      # moves -0.5, -0.5, -0.25
            ("two runs, w = 0, limit 100", "huber_gradient", (np.zeros(2), X, y, 100), [-9.5, -14.0]),
            ("two runs, w = 0, limit 2", "huber_gradient", (np.zeros(2), X, y, 2), [-2.0, -3.0])):
        try:
            got = getattr(module, function)(*arguments)
        except NotImplementedError:
            got = None
        if got is None or not np.allclose(got, want, atol=1e-6):
            problems.append(f"{function}, {case}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Both functions are right.")
