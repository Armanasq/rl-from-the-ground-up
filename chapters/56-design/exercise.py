"""Exercises of chapter 56. Fill in the functions, then run   python exercise.py"""
import sys


def plan_runs(spread, effect, reach=0.84):
    """Runs per group as a whole number, rounded up: 2 (1.96 + reach)^2 (spread / effect)^2."""
    raise NotImplementedError


def fair_choice(scores):
    """scores[step size] is a list of results from the tuning runs. Return the step size with the highest mean.

    If two have the same mean, return the smaller step size.
    """
    raise NotImplementedError


def says(low, high, matters):
    """What an interval of a difference says: 'difference', 'no difference that matters' or 'undecided'.

    A difference: 0 is outside. No difference that matters: 0 is inside, and both ends are closer to 0 than matters.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # 2 x 2.8^2 = 15.68; times 1.5^2 = 35.28; for half the effect four times as much, 141.12
    for name, arguments, want in (("plan_runs", (15, 10), 36), ("plan_runs", (15, 5), 142), ("plan_runs", (1, 1, 1.28), 21),
                                  ("fair_choice", ({0.1: [1, 3], 0.5: [4, 4], 0.9: [9, 0]},), 0.9), ("fair_choice", ({0.5: [2], 0.2: [1, 3]},), 0.2),
                                  ("says", (0.5, 3, 2), "difference"), ("says", (-3, -1, 2), "difference"), ("says", (-1, 1.5, 2), "no difference that matters"), ("says", (-1, 2.5, 2), "undecided")):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
