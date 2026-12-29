"""Exercises of chapter 57. Fill in the functions, then run   python exercise.py"""
import sys


def middle_half(x):
    """The interquartile mean of a list. Leave out the lowest and the highest quarter, each rounded down to whole runs."""
    raise NotImplementedError


def chance_to_beat(x, y):
    """The share of all pairs in which a run of x is above a run of y. A draw counts half."""
    raise NotImplementedError


def chance_of_a_find(k, level=0.05):
    """The chance that at least one of k independent comparisons of equal learners looks real by accident."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # 1 to 8: 3, 4, 5 and 6 remain. Five runs: a quarter is 1.25, so one goes on each side and 0.90, 0.95, 0.96 remain
    # pairs of [1, 3] and [2, 3]: loss, loss, win, draw. Two comparisons: 1 - 0.95 x 0.95
    for name, arguments, want in (("middle_half", ([8, 1, 7, 2, 6, 3, 5, 4],), 4.5), ("middle_half", ([0.90, 0.96, 0.40, 0.99, 0.95],), 0.936667), ("middle_half", ([1, 2, 6],), 3),
                                  ("chance_to_beat", ([1, 3], [2, 3]), 0.375), ("chance_to_beat", ([1, 1], [1]), 0.5), ("chance_of_a_find", (2,), 0.0975), ("chance_of_a_find", (1, 0.01), 0.01)):
        try:
            got = getattr(module, name)(*arguments)
            wrong = abs(got - want) > 1e-6
        except NotImplementedError:
            got, wrong = "nothing yet", True
        if wrong:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
