"""Exercises of chapter 41. Fill in the functions, then run   python exercise.py"""
import math
import sys


def scaled(total, random, expert):
    """0 for the average return of a random driver, 100 for the expert's."""
    raise NotImplementedError


def coverage(wanted, logged):
    """wanted[i] and logged[i] are the shares of steps that the best policy and the log spend on
    pair i. Return the largest ratio over the pairs that the best policy uses. It is infinite if
    one of them is missing in the log."""
    raise NotImplementedError


def careful_choice(averages, visits, width):
    """The index of the largest average - width / sqrt(visits). Options without a visit are never
    chosen."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    for name, arguments, want in (("scaled", (-300, -1200, -200), 90.0), ("scaled", (-1200, -1200, -200), 0.0),
                                  ("coverage", ([0.5, 0.5, 0], [0.25, 0.1, 0.65]), 5.0), ("coverage", ([0.5, 0.5], [1.0, 0.0]), math.inf),
                                  ("careful_choice", ([9.0, 8.0, 7.5], [1, 16, 4], 0.0), 0),
                                  ("careful_choice", ([9.0, 8.0, 7.5], [1, 16, 4], 2.0), 1), ("careful_choice", ([9.0, 8.0], [0, 1], 1.0), 1)):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        except ZeroDivisionError:
            got = "a division by zero"
        if got != want and not (isinstance(got, float) and abs(got - want) < 1e-9):
            problems.append(f"{name}{arguments}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
