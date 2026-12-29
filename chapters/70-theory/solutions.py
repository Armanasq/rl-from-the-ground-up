"""One way to solve the exercises of chapter 70.   python solutions.py"""
from math import ceil, log, sqrt

import exercise


def visits_needed(width, doubt):
    return ceil(log(2 / doubt) / (2 * width**2))


def value_error(errors, visits):
    return sum(e * n for e, n in zip(errors, visits))


def doubt_left(tried, log_term):
    return 1 if tried == 0 else min(1, sqrt(log_term / (2 * tried)))


if __name__ == "__main__":
    import sys
    print("\n".join(exercise.grade(sys.modules[__name__])) or "Everything is right.")
