"""Solutions of chapter 52, printed in the text and checked by validate.py."""
from math import exp


def others(pay):
    return [r - (sum(pay) - r) / (len(pay) - 1) for r in pay]


def push(pay, tokens):
    average = sum(pay) / len(pay)
    return [(r - average) / t for r, t in zip(pay, tokens)]


def whole_ratio(new, old):
    return exp(sum(a - b for a, b in zip(new, old)) / len(new))


def answers_for_one(share, group):
    return group / (1 - share ** group - (1 - share) ** group)
