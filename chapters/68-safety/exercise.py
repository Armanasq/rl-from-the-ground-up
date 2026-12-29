"""Exercises of chapter 68. Fill in the functions, then run   python exercise.py"""
import sys


def coin(one, other, limit):
    """Two plans, each as (average total, chance of a fall), and a limit between their two chances.

    Returns how often to take the first plan so that the chance of a fall is exactly the limit, the average total of the
    mixture, and the price of a fall at which both plans are equally good.
    """
    raise NotImplementedError


def worst_part(runs, share):
    """The average of the worst `share` of a list of totals. share times the number of runs is a whole number."""
    raise NotImplementedError


def new_price(price, falls, runs, limit, rate):
    """The price after a batch of runs: up by rate times (rate of falls minus limit), and never below 0."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    cases = (("coin", ((6, 0.3), (2, 0.1), 0.15), (0.25, 3, 20)),              # 0.1 + 0.25 x 0.2 = 0.15, 2 + 0.25 x 4 = 3, 4 / 0.2 = 20
             ("coin", ((1, 0.5), (0, 0), 0.5), (1, 1, 2)),
             ("worst_part", ([4, -8, 1, 0, 7, 3, -2, 5, 6, 2], 0.2), -5),      # the worst two are -8 and -2
             ("worst_part", ([1, 3], 1), 2),
             ("new_price", (2, 4, 50, 0.05, 10), 2.3),                         # 0.08 - 0.05 = 0.03
             ("new_price", (0.2, 0, 50, 0.05, 10), 0))                         # 0.2 - 0.5 is below 0
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = None
        pairs = zip(got, want) if isinstance(want, tuple) and got is not None else [(got, want)]
        if got is None or any(abs(a - b) > 1e-9 for a, b in pairs):
            problems.append(f"{name}{given}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
