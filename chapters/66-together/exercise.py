"""Exercises of chapter 66. Fill in the functions, then run   python exercise.py"""
import sys


def indifferent(a, b, c, d):
    """A 2 x 2 game against each other. The row player gets a, b in the first row and c, d in the second.

    Neither player has a single best choice. Returns the chance of the first row, the chance of the first column and
    the value, each found by making the other side indifferent.
    """
    raise NotImplementedError


def best_answers(table, i, j):
    """Both players get table[i][j]. True if neither can gain by changing only their own choice."""
    raise NotImplementedError


def additive(table):
    """The nearest table of the form row number + column number: row average + column average - average of all."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    lift = [[8, -12, -12], [-12, 0, 0], [-12, 0, 0]]
    cases = (("indifferent", (-1, 2, 1, -1), (0.4, 0.6, 0.2)),      # -y + 2(1 - y) = y - (1 - y), so 5y = 3; -x + (1 - x) = 2x - (1 - x), so 5x = 2
             ("indifferent", (1, -1, -1, 1), (0.5, 0.5, 0)),
             ("indifferent", (3, 0, 1, 2), (0.25, 0.5, 1.5)),       # 3y = 2 - y;  3x + 1 - x = 2 - 2x
             ("best_answers", (lift, 0, 0), True), ("best_answers", (lift, 1, 2), True), ("best_answers", (lift, 0, 1), False),
             ("additive", ([[1, 0], [0, 1]],), [[0.5, 0.5], [0.5, 0.5]]),
             ("additive", ([[4, 2], [0, 6]],), [[2, 4], [2, 4]]))   # rows 3, 3; columns 2, 4; all 3
    flat = lambda x: [z for y in x for z in flat(y)] if isinstance(x, (list, tuple)) else [x]
    problems = []
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = None
        if got is None or len(flat(got)) != len(flat(want)) or any(abs(a - b) > 1e-9 for a, b in zip(flat(got), flat(want))):
            problems.append(f"{name}{given}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
