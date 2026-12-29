"""Exercises of chapter 63. Fill in the functions, then run   python exercise.py"""
import sys
from fractions import Fraction


def careful(code):
    """How many presses does a careful player need for this lock?

    code: a list with the right button of every door, 0 or 1. At a new door the player tries button 0 first. A wrong button sends the
    player back to the first door. The player remembers everything and never repeats a mistake.
    """
    raise NotImplementedError


def novelty(history, picture):
    """The pseudo-count of a picture.

    history: a list of pictures, each a tuple of parts such as ("red", "left"). The model takes the share of the history in which the
    first part was the same, times the share for the second part, and so on. Compute it before and after the picture is added to the
    history, and put both into the formula of the pseudo-count. Return 0 if the model gives the picture no chance before.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    red_left, blue_right = ("red", "left"), ("blue", "right")
    for name, call, want in (
            ("careful", lambda: module.careful([0, 0, 0]), 3),
            # press 1 is wrong, then 0 is known to be wrong: 1, and door 2 with 0
            ("careful", lambda: module.careful([1, 0]), 3),
            # door 3 is wrong at the third press, then three right ones
            ("careful", lambda: module.careful([0, 0, 1]), 6),
            # wrong, right, wrong, right, right
            ("careful", lambda: module.careful([1, 1]), 5),
            # 2/3 before and 3/4 after: 2/3 x 1/4 / (1/12) = 2, the real count
            ("novelty", lambda: module.novelty([("a",), ("b",), ("a",)], ("a",)), 2),
            # 1/4 before and 4/9 after
            ("novelty", lambda: module.novelty([red_left, blue_right], ("red", "right")), Fraction(5, 7)),
            ("novelty", lambda: module.novelty([red_left, blue_right], ("green", "left")), 0)):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        if isinstance(got, str) or got is None or abs(got - want) > 1e-9:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
