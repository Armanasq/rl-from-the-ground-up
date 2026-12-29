"""Solutions of the exercises of chapter 51."""
from math import exp


def weights(pay):
    if max(pay) == min(pay):
        return [0.0] * len(pay)
    average = sum(pay) / len(pay)
    scatter = (sum((r - average) ** 2 for r in pay) / len(pay)) ** 0.5
    return [(r - average) / scatter for r in pay]


def silent(share, group):
    return share ** group + (1 - share) ** group


def loss(new, old, weight, clip):
    total = 0
    for logs, before, w in zip(new, old, weight):
        ratios = [exp(a - b) for a, b in zip(logs, before)]
        total += sum(min(x * w, min(max(x, 1 - clip), 1 + clip) * w) for x in ratios) / len(ratios)
    return -total / len(new)
