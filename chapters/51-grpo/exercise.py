"""Exercises of chapter 51. Fill in the functions, then run   python exercise.py"""
import sys
from math import isclose, isnan


def weights(pay):
    """pay: the rewards of all answers to one question, a list. Return the list of their weights: reward minus average, divided by the scatter of the group (the root of the average squared distance).

    If all rewards are equal, return zeros.
    """
    raise NotImplementedError


def silent(share, group):
    """Return the probability that all answers of a group get the same reward, 1 or 0, if each of them is right with probability share."""
    raise NotImplementedError


def loss(new, old, weight, clip):
    """The loss of the chapter without the distance to the first writer.

    new and old: for every answer a list with the logarithms of the probabilities of its tokens. The lists have different lengths. weight: one number for each answer.
    Average over the tokens of each answer first, then over the answers.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems, half, up = [], 0.5 ** 0.5, 0.4054651081081644                     # up = ln 1.5
    # one of five is right: average 1/5, scatter 2/5, so 2 and -1/2
    cases = [("weights", ([0, 0, 1, 0, 0],), [-0.5, -0.5, 2, -0.5, -0.5]), ("weights", ([1, 1],), [0, 0]), ("weights", ([0.7] * 7,), [0] * 7), ("weights", ([3, 1],), [1, -1]), ("weights", ([5],), [0]), ("weights", ([2, 0, 0],), [2 * half, -half, -half])]
    cases += [("silent", (0.5, 2), 0.5), ("silent", (0.1, 2), 0.82), ("silent", (1, 8), 1), ("silent", (0.5, 4), 0.125)]
    # first answer: ratios 1.5 and 1, weight 1, clipped at 1.2: (1.2 + 1) / 2 = 1.1. second: ratio 1.5, weight -1, not clipped: -1.5. average -0.2
    cases += [("loss", ([[up, 0.0], [up]], [[0.0, 0.0], [0.0]], [1, -1], 0.2), 0.2), ("loss", ([[0.0], [0.0, 0.0, 0.0]], [[0.0], [0.0, 0.0, 0.0]], [2, 1], 0.2), -1.5)]
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = None
        except (ValueError, IndexError, ZeroDivisionError, TypeError) as error:
            got = type(error).__name__
        numbers = got if isinstance(got, (list, tuple)) else [got]
        wanted = want if isinstance(want, list) else [want]
        if len(numbers) != len(wanted) or any(x is None or isinstance(x, str) or isnan(x) or not isclose(x, y, abs_tol=1e-9) for x, y in zip(numbers, wanted)):
            problems.append(f"{name}{given}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
