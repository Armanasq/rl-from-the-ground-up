"""Exercises of chapter 60. Fill in the functions, then run   python exercise.py"""
import sys


def read_dot(pixel, low, high):
    """low and high are two ticks, each (pixel, value). Return the value that belongs to the pixel of a dot."""
    raise NotImplementedError


def change(walk, w, alpha, lam):
    """The weights after one walk, by equation (4) of the paper.

    walk is a string such as "DCDEFG", w a dictionary from B, C, D, E, F to predictions. A is worth 0 and G is worth 1.
    All predictions are those from before the walk. Return a new dictionary.
    """
    raise NotImplementedError


def looks_like(published, studies, reading):
    """Does the published number lie among ours? studies is a list of the same number from many repeated studies.

    True if it is at most `reading` below the smallest or above the largest of them.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    half = dict.fromkeys("BCDEF", 0.5)
    slope = {"B": 0.1, "C": 0.3, "D": 0.5, "E": 0.7, "F": 0.9}
    problems = []
    for name, arguments, want in (
            ("read_dot", (150, (200, 0.1), (100, 0.2)), 0.15), ("read_dot", (90, (200, 0.1), (100, 0.2)), 0.21),
            # all predictions are equal, so only the last move counts: 0.4 (1 - 0.5) = 0.2, and D gets half of a half of it
            ("change", ("DEFG", half, 0.4, 0), half | {"F": 0.7}), ("change", ("DEFG", half, 0.4, 0.5), half | {"F": 0.7, "E": 0.6, "D": 0.55}),
            # errors of the moves D C, C B, B A: -0.2, -0.2, -0.1. With lambda 1 they add up: D -0.5, C -0.3, B -0.1, times 0.5
            ("change", ("DCBA", slope, 0.5, 1), slope | {"D": 0.25, "C": 0.15, "B": 0.05}),
            # D is visited twice: errors D C -0.2, C D 0.2, D E 0.2, E F 0.2, F G 0.1. With lambda 0 D changes by 0.5 (-0.2 + 0.2)
            ("change", ("DCDEFG", slope, 0.5, 0), {"B": 0.1, "C": 0.4, "D": 0.5, "E": 0.8, "F": 0.95}),
            ("looks_like", (0.19, [0.12, 0.10, 0.14], 0.001), False), ("looks_like", (0.1405, [0.12, 0.10, 0.14], 0.001), True), ("looks_like", (0.09, [0.12, 0.10, 0.14], 0.001), False)):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        same = got == want if isinstance(want, bool) or isinstance(got, str) else all(abs(got[k] - want[k]) < 1e-9 for k in want) if isinstance(want, dict) else abs(got - want) < 1e-9
        if not same:
            problems.append(f"{name}{arguments}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
