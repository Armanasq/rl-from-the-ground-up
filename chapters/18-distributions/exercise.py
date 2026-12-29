"""Exercises of chapter 18. Fill in the functions, then run   python exercise.py"""
import sys


def back_onto_grid(place, atoms):
    """atoms: equally spaced numbers in rising order. The shares that a run with total `place` gives to each atom, as a list."""
    raise NotImplementedError


def level_step(mark, total, level, alpha):
    """Move the mark for one observed total: up by alpha * level if the total lies above, down by alpha * (1 - level) if it lies below."""
    raise NotImplementedError


def worst_average(totals, share):
    """The average of the worst `share` of equally likely totals. share * len(totals) is a whole number."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    def grid(*args):
        return lambda: [round(v, 6) for v in module.back_onto_grid(*args)]

    problems = []
    for name, call, want in (
            ("back_onto_grid between two atoms", grid(1.4, [0, 1, 2]), [0, 0.6, 0.4]),
            ("back_onto_grid on an atom", grid(1, [0, 1, 2]), [0, 1, 0]),
            ("back_onto_grid above the last atom", grid(7, [0, 1, 2]), [0, 0, 1]),
            ("back_onto_grid with a wide grid", grid(-3, [-10, 0, 10]), [0.3, 0.7, 0]),
            ("level_step up", lambda: round(module.level_step(4, 6, 0.25, 2), 6), 4.5),
            ("level_step down", lambda: round(module.level_step(4, -12, 0.25, 2), 6), 2.5),
            ("worst_average", lambda: module.worst_average([20, 0, 30, 10], 0.5), 5)):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
