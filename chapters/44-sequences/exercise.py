"""Exercises of chapter 44. Fill in the functions, then run   python exercise.py"""
import sys


def points_to_come(points):
    """A list of the points of one run. Return, for every step, the sum from this step to the end."""
    raise NotImplementedError


def moves_for(runs, wish):
    """runs is a list of (move, total). Return a dictionary with the share of each move among the runs that
    ended with this total. If there is none, take the runs whose total is nearest to the wish."""
    raise NotImplementedError


def average_after(shares, value):
    """shares comes from moves_for, value[move] is the average result of a move. What does one get on
    average by choosing with these shares?"""
    raise NotImplementedError


DOORS = [("left", 2)] * 4 + [("right", 8)] + [("right", 0)] * 7
TESTS = (("points_to_come", ([1, 3, 0, 2],), [6, 5, 2, 2]), ("points_to_come", ([5],), [5]),
         ("moves_for", (DOORS, 8), {"right": 1.0}), ("moves_for", (DOORS, 3), {"left": 1.0}),
         ("moves_for", ([("a", 1), ("b", 1), ("b", 1), ("b", 1), ("a", 9)], 1), {"a": 0.25, "b": 0.75}),
         ("average_after", ({"right": 1.0}, {"left": 2, "right": 1}), 1.0), ("average_after", ({"a": 0.25, "b": 0.75}, {"a": 4, "b": 8}), 7.0))


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    for name, arguments, want in TESTS:
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}{arguments}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
