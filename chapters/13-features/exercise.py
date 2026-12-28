"""Exercises of chapter 13. Fill in the functions, then run   python exercise.py"""
import sys


def active_tiles(x, grids, width):
    """The number of the active tile in each grid, as a list.

    Grid g is shifted by g / grids of a tile, so its tile number is the whole part of x / width + g / grids.
    """
    raise NotImplementedError


def update(w, x, reward, x_new, terminated, alpha, gamma):
    """One step of semi-gradient TD. w, x and x_new are lists of the same length. Change w in place."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []

    def after(*arguments):
        w = [1.0, 2.0]
        module.update(w, *arguments)
        return [round(x, 9) for x in w]

    # value of [1, 1] is 3, of [0, 2] is 4; target 1 + 0.5 x 4 = 3, no error; at an end the target is 1, the error -2
    for name, call, want in (("active_tiles", lambda: list(module.active_tiles(0.45, 2, 0.25)), [1, 2]), ("active_tiles", lambda: list(module.active_tiles(0.1, 4, 0.25)), [0, 0, 0, 1]),
                             ("update", lambda: after([1, 1], 1, [0, 2], False, 0.1, 0.5), [1.0, 2.0]), ("update", lambda: after([1, 1], 1, [0, 2], True, 0.1, 0.5), [0.8, 1.8]),
                             ("update", lambda: after([1, 0], 0, [0, 1], False, 0.5, 1), [1.5, 2.0])):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
