"""Exercises of chapter 00. Fill in the two functions, then run   python exercise.py"""
import sys


def corridor_step(place, action):
    """A corridor of five places, 0 to 4. `action` is "left" or "right".

    Entering place 4 pays 5 and ends the episode. Every other move costs 1. Walking left from place 0 is a bump.
    Return (new place, reward, whether the episode has ended).
    """
    raise NotImplementedError


def totals_to_come(rewards):
    """For each reward in the list, the sum of that reward and all later ones. [-1, -1, 3] gives [1, 2, 3]."""
    raise NotImplementedError


def grade(module):
    """Compare a module's two functions with answers worked out by hand."""
    problems = []
    for function, arguments, want in (("corridor_step", (0, "right"), (1, -1, False)), ("corridor_step", (0, "left"), (0, -1, False)),
                                      ("corridor_step", (2, "left"), (1, -1, False)), ("corridor_step", (3, "right"), (4, 5, True)),
                                      ("totals_to_come", ([-1, -1, 3],), [1, 2, 3]), ("totals_to_come", ([-1, -1, -1, -1, 10],), [6, 7, 8, 9, 10]),
                                      ("totals_to_come", ([],), [])):
        try:
            got = getattr(module, function)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{function}{arguments} gave {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Both functions are right.")
