"""Exercises of chapter 69. Fill in the functions, then run   python exercise.py"""
import sys


def count_flats(places, walls):
    """In how many ways can a charger, the stairs and some walls (all alike) be put on different places?"""
    raise NotImplementedError


def split_loss(promised, real, best_real):
    """A plan was promised a total by the simulator and gets `real` on the real floor, where `best_real` is possible.

    Returns the part of the loss that no plan could avoid, and the part that a better plan would have saved.
    """
    raise NotImplementedError


def randomised_plan(table, slips, low, high):
    """table[plan][k] is the total of a plan at slips[k]. The plan with the best average over the slips from low to high."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    table, slips = [[6, 2, -4], [3, 2, 1], [1, 1, 1.5]], [0, 0.2, 0.4]
    cases = (("count_flats", (3, 1), 6),                               # 3 x 2 x 1
             ("count_flats", (12, 2), 5940),                           # 12 x 11 x 45
             ("split_loss", (5, -1, 2), [3, 3]),
             ("randomised_plan", (table, slips, 0, 0), 0),
             ("randomised_plan", (table, slips, 0, 0.4), 1),           # averages 4/3, 2, 7/6
             ("randomised_plan", (table, slips, 0.4, 0.4), 2))
    problems = []
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = None
        flat = lambda x: list(x) if isinstance(x, (list, tuple)) else [x]
        if got is None or len(flat(got)) != len(flat(want)) or any(abs(a - b) > 1e-9 for a, b in zip(flat(got), flat(want))):
            problems.append(f"{name}{given}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
