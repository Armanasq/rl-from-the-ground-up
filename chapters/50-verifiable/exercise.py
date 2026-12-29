"""Exercises of chapter 50. Fill in the functions, then run   python exercise.py"""
import sys
from math import isclose


def last_number_is_right(problem, answer):
    """problem: a pair of numbers, answer: text such as "524,634.". True if the answer ends with a full stop and its last number is the sum.

    It must not fail on odd texts such as "" or ",." or "6345.".
    """
    raise NotImplementedError


def enough_answers(shares, goal):
    """shares: for every question the probability that one answer is right (all above 0). Return the smallest n for which best of n has a right answer to a share goal of the questions, on average."""
    raise NotImplementedError


def pays_off_after(answers_for_training, share, n):
    """Best of n stops at the first right answer. Return the number of questions after which it has written as many answers more than a single try as the training did."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    cases = [("last_number_is_right", ((348, 286), t), want) for t, want in (("634.", True), ("524,634.", True), ("634,524.", False), ("634", False), ("6345.", False), ("1634.", False), ("", False), (",.", False), ("0634.", False))]
    # one half: 1/2, 3/4, 7/8; half of the questions sure, half with 1/2: 3/4, 7/8, 15/16
    cases += [("enough_answers", ([0.5], 0.8), 3), ("enough_answers", ([1.0, 0.5], 0.9), 3), ("enough_answers", ([1.0], 0.99), 1), ("enough_answers", ([0.5, 0.5], 0.5), 1)]
    # share 1/2 and n = 2: a second answer in half of the cases, so 1/2 more per question; n = 3: 1/2 + 1/4 more
    cases += [("pays_off_after", (1000, 0.5, 2), 2000.0), ("pays_off_after", (900, 0.5, 3), 1200.0)]
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = None
        except (ValueError, IndexError, ZeroDivisionError) as error:
            got = type(error).__name__
        if got is None or isinstance(got, str) or isinstance(want, bool) and not isinstance(got, bool) or not isclose(got, want, rel_tol=1e-9):
            problems.append(f"{name}{given}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
