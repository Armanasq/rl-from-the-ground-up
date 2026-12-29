"""Exercises of chapter 55. Fill in the functions, then run   python exercise.py"""
import sys


def wrong_rows(rows):
    """rows is a list of (name, score, random, human, printed percentage). Return the names whose printed percentage
    does not follow from 100 * (score - random) / (human - random). Allow for rounding to two digits."""
    raise NotImplementedError


def fewest(old, new):
    """The smallest number of games that must be taken out so that the mean of `new` is no longer above the mean of `old`."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # 100 * (60 - 10) / (110 - 10) = 50; 100 * (-15 + 20) / (-10 + 20) = 50; 100 * (30 - 20) / (10 - 20) = -100, printed without its sign
    table = [("Rain", 60, 10, 110, 50.0), ("Tennis", -15, -20, -10, 50.0), ("Pinball", 30, 20, 10, 100.0), ("Maze", 20, 0, 60, 33.33), ("Chess", 20, 0, 60, 33.0)]
    for name, arguments, want in (("wrong_rows", (table,), ["Pinball", "Chess"]),
                                  ("fewest", ([0, 0, 0, 0], [9, -1, -1, -1]), 1), ("fewest", ([1, 2, 3], [1, 2, 3]), 0),
                                  ("fewest", ([0, 0, 0, 0, 0], [5, 4, 3, -4, -5]), 1), ("fewest", ([0, 0, 0, 0, 0], [5, 4, 3, -2, -2]), 2), ("fewest", ([0, 0], [1, 2]), 2)):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    found = grade(sys.modules[__name__])
    print("\n".join(found) or "All answers agree.")
