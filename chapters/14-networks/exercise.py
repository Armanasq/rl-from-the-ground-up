"""Exercises of chapter 14. Fill in the functions, then run   python exercise.py"""
import sys


def predict(x, w, b, a, c):
    """The output of a network with one hidden layer of ReLU units for one number x. w, b and a are lists of the same length."""
    raise NotImplementedError


def slopes(x, w, b, a, c, target):
    """The slopes of (output - target) ** 2 for a network with a single hidden unit.

    Return them in the order w, b, a, c. For the slope of relu at exactly 0 use 0.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # x = 1, w = 2, b = -1: the unit gives 1, the output is 3 x 1 + 0.5 = 3.5, the error 1.5, its slope 3
    for name, call, want in (("predict", lambda: module.predict(0.6, [1, 1, 1], [0, -0.2, -0.5], [1, -2, 4], 0), 0.2), ("predict", lambda: module.predict(-1, [1, -1], [0, 0], [5, 2], 1), 3),
                             ("slopes", lambda: list(module.slopes(1, 2, -1, 3, 0.5, 2)), [9, 9, 3, 3]), ("slopes", lambda: list(module.slopes(1, -2, -1, 3, 0.5, 2)), [0, 0, 0, -3])):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        close = got != "nothing yet" and all(abs(g - v) < 1e-9 for g, v in zip(*((x if isinstance(x, list) else [x]) for x in (got, want))))
        if not close:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
