"""Exercises of chapter 52. Fill in the functions, then run   python exercise.py"""
import sys
from math import isclose, isnan


def others(pay):
    """pay: the rewards of all answers to one question, a list with at least two numbers. Return the list of the weights of RLOO: each reward minus the average of the OTHER rewards."""
    raise NotImplementedError


def push(pay, tokens):
    """How hard GRPO pushes the logarithm of the probability of each whole answer in the first step, but without dividing by the scatter: reward minus average of the group, divided by the number of tokens of the answer.

    pay and tokens: one number for each answer. Return a list.
    """
    raise NotImplementedError


def whole_ratio(new, old):
    """The ratio of GSPO for one answer. new and old: the logarithms of the probabilities of its tokens. It is the product of all token ratios, to the power of one over the number of tokens."""
    raise NotImplementedError


def answers_for_one(share, group):
    """DAPO throws away a group if all its answers are right or all are wrong. Return how many answers have to be written on average until one group can be used, if each answer is right with probability share, 0 < share < 1."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems, ln2 = [], 0.6931471805599453
    # one of four right: the others of the right one have the average 0, those of a wrong one 1/3
    cases = [("others", ([1, 0, 0, 0],), [1, -1 / 3, -1 / 3, -1 / 3]), ("others", ([2, 5],), [-3, 3]), ("others", ([1, 1, 1],), [0, 0, 0]), ("others", ([0, 0.5, 1],), [-0.75, 0, 0.75])]
    # average 1/2, so 1/2 or -1/2, over 4, 12, 4 and 8 tokens
    cases += [("push", ([1, 1, 0, 0], [4, 12, 4, 8]), [1 / 8, 1 / 24, -1 / 8, -1 / 16]), ("push", ([0, 0], [3, 9]), [0, 0])]
    # one token doubled and three unchanged: the fourth root of 2. doubled and halved: 1
    cases += [("whole_ratio", ([ln2, 0.0, -1.0, 0.0], [0.0, 0.0, -1.0, 0.0]), 2 ** 0.25), ("whole_ratio", ([ln2, -ln2], [0.0, 0.0]), 1), ("whole_ratio", ([-ln2], [0.0]), 0.5)]
    # pairs at one half: every second pair is mixed, so 2 pairs. three answers at one half: 3 / (1 - 1/4)
    cases += [("answers_for_one", (0.5, 2), 4), ("answers_for_one", (0.5, 3), 4), ("answers_for_one", (0.1, 2), 2 / 0.18)]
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
