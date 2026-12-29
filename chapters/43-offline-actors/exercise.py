"""Exercises of chapter 43. Fill in the functions, then run   python exercise.py"""
import math
import sys


def best_mixture(peak, logged, trust):
    """The action a with the largest trust * (-(a - peak)^2) - (a - logged)^2."""
    raise NotImplementedError


def expectile(values, tau):
    """The number m for which tau * (sum of the distances of the values above m) = (1 - tau) * (sum of the distances of those below m)."""
    raise NotImplementedError


def weights(advantages, beta, largest=100.0):
    """exp(beta * advantage) for every entry, but never more than `largest`."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    for name, arguments, want in (("best_mixture", (2.0, 0.0, 1.0), 1.0), ("best_mixture", (2.0, 0.0, 4.0), 1.6), ("best_mixture", (-1.0, 1.0, 0.0), 1.0),
                                  ("expectile", ([0.0, 1.0], 0.9), 0.9), ("expectile", ([1.0, 2.0, 6.0], 0.5), 3.0), ("expectile", ([0.0, 0.0, 0.0, 4.0], 0.75), 2.0),
                                  ("weights", ([0.0, math.log(2), -math.log(2)], 2.0), [1.0, 4.0, 0.25]), ("weights", ([10.0], 1.0), [100.0])):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        numbers = lambda x: x if isinstance(x, list) else [x]
        if isinstance(got, str) or len(numbers(got)) != len(numbers(want)) or any(abs(a - b) > 1e-6 for a, b in zip(numbers(got), numbers(want))):
            problems.append(f"{name}{arguments}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
