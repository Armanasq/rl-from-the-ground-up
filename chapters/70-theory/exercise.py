"""Exercises of chapter 70. Fill in the functions, then run   python exercise.py"""
import sys


def visits_needed(width, doubt):
    """The smallest number of visits after which Hoeffding promises that the average is within `width` of the chance,
    above or below, except with the probability `doubt`."""
    raise NotImplementedError


def value_error(errors, visits):
    """The simulation lemma for one start: how much the value in the wrong world differs from the true one.

    errors: for each room, the error of one move. visits: for each room, the discounted visits in the wrong world.
    """
    raise NotImplementedError


def doubt_left(tried, log_term):
    """The bonus of a button that was tried `tried` times: the root of log_term / (2 x tried), at most 1, and 1 if it was never tried."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    cases = (("visits_needed", (0.05, 0.01), 1060),              # ln 200 = 5.2983, divided by 2 x 0.0025 is 1059.7
             ("visits_needed", (0.1, 0.05), 185),                # ln 40 = 3.6889, divided by 0.02 is 184.4
             ("value_error", ([0.5, -1, 0], [2, 0.5, 7]), 0.5),  # 1 - 0.5 + 0
             ("doubt_left", (8, 4), 0.5),                        # 4 / 16 = 0.25
             ("doubt_left", (1, 18), 1),                         # the root of 9 is 3, cut to 1
             ("doubt_left", (0, 18), 1))
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = None
        if got is None or abs(got - want) > 1e-9:
            problems.append(f"{name}{given}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
