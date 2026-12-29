"""Exercises of chapter 54. Fill in the functions, then run   python exercise.py"""
import sys
from math import isclose


def careful_checker(total, answer):
    """True if the answer is finished with a full stop and its last number is written exactly like the total. It may never raise an error, whatever the answer is.
    total: a whole number, answer: any text, for example "524,634." """
    raise NotImplementedError


def sample_size(share, sure):
    """How many answers must a person check, so that a trick with this share is seen at least once with probability sure?"""
    raise NotImplementedError


def leak_share(score, fresh, memory=1.0):
    """score: share of right answers in the public test, fresh: in new questions of the same kind, memory: share of right answers in questions that were in the homework.
    Return the share of the public test that has leaked."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    cases = [("careful_checker", (634, a), w) for a, w in (("634.", True), ("524,634.", True), ("634,524.", False), ("634", False), (".", False), ("", False), ("524,.", False), ("1634.", False), ("0634.", False), ("6?4.", False), ("634..", False))]
    cases += [("sample_size", (0.05, 0.95), 59), ("sample_size", (0.5, 0.75), 2), ("sample_size", (0.001, 0.95), 2995),              # 0.95^59 = 0.0485, 0.95^58 = 0.0510; 0.5^2 = 0.25
              ("leak_share", (0.2, 0.0), 0.2), ("leak_share", (0.91, 0.90), 0.1), ("leak_share", (0.62, 0.5, 0.8), 0.4)]                # 0.4 x 0.8 + 0.6 x 0.5 = 0.62
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = "nothing yet"
        except Exception as error:                                         # the reader's function broke down, and that is a fail
            got = type(error).__name__
        if isinstance(got, str) or got is None or not isclose(got, want, abs_tol=1e-6):
            problems.append(f"{name}{given}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
