"""Exercises of chapter 26. Fill in the functions, then run   python exercise.py"""
import math
import sys


def one_move(new_log, old_log, gain, clip=0.2):
    """What one move adds to the clipped objective, and the slope of that number for the ratio."""
    raise NotImplementedError


def normalise(gains):
    """Subtract the average and divide by the standard deviation (the one with n - 1)."""
    raise NotImplementedError


def step_size(first, update, updates):
    """The step size before update number `update`, counted from 0. It falls on a straight line and would be 0 after the last one."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    tidy = lambda x: tuple(round(v, 9) for v in x) if isinstance(x, (tuple, list)) else round(x, 9)
    log = math.log
    for name, call, want in (("one_move", lambda: module.one_move(log(0.5), log(0.25), 3), (3.6, 0)),          # ratio 2, a good move
                             ("one_move", lambda: module.one_move(log(0.1), log(0.2), 3), (1.5, 3)),            # ratio 0.5, a good move
                             ("one_move", lambda: module.one_move(log(0.1), log(0.2), -3), (-2.4, 0)),          # ratio 0.5, a bad move
                             ("one_move", lambda: module.one_move(log(0.5), log(0.25), -3), (-6, -3)),          # ratio 2, a bad move
                             ("normalise", lambda: module.normalise([4, 5, 9]), ((4 - 6) / 7 ** 0.5, (5 - 6) / 7 ** 0.5, (9 - 6) / 7 ** 0.5)),
                             ("step_size", lambda: module.step_size(0.001, 0, 40), 0.001), ("step_size", lambda: module.step_size(0.001, 30, 40), 0.00025)):
        try:
            got = tidy(call())
        except NotImplementedError:
            got = "nothing yet"
        if got != tidy(want):
            problems.append(f"{name}: got {got}, expected {tidy(want)}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
