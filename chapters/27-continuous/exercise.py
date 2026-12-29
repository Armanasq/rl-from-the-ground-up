"""Exercises of chapter 27. Fill in the functions, then run   python exercise.py"""
import math
import sys


def cost_of_gain(k, q, r, gamma):
    """The number p in the value -p s^2 - c of the rule "push -k s" on the rail, where a move costs q s^2 + r a^2 and s' = s + a + gust."""
    raise NotImplementedError


def log_density(a, mean, std):
    """The log-density of an action with several parts. All three arguments are lists of the same length."""
    raise NotImplementedError


def log_squashed(u, mean, std):
    """The log-density of the action tanh(u). u, mean and std are lists. It must work for u = 30 too."""
    raise NotImplementedError


def to_motor(a, low, high):
    """From -1 ... 1 to low ... high."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    half = 0.5 * math.log(2 * math.pi)
    for name, args, want in (("cost_of_gain", (0.5, 3, 4, 0.8), 5), ("cost_of_gain", (1, 3, 4, 0.8), 7), ("cost_of_gain", (0, 3, 4, 0.8), 15),
                             ("log_density", ([1], [0], [1]), -0.5 - half), ("log_density", ([1, 2], [0, 2], [1, 0.5]), -0.5 - half + math.log(2) - half),
                             ("log_squashed", ([0], [0], [1]), -half), ("log_squashed", ([1], [0], [1]), -0.5 - half + 2 * math.log(math.cosh(1))),
                             # for u = 30 the slope of tanh is 4 exp(-60), so its logarithm is 1.386294 - 60
                             ("log_squashed", ([30], [30], [1]), -half - math.log(4) + 60),
                             ("to_motor", (-1, -2, 2), -2), ("to_motor", (0.5, 0, 10), 7.5)):
        try:
            got = getattr(module, name)(*args)
            fine = abs(got - want) < 1e-9
        except NotImplementedError:
            got, fine = "nothing yet", False
        except (ValueError, ZeroDivisionError) as error:
            got, fine = f"an error ({error})", False
        if not fine:
            problems.append(f"{name}{args}: got {got}, expected {round(want, 6)}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
