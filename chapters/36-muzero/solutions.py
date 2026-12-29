"""The printed solutions of exercise.py."""
import math


def score(total, n, prior, parent_n, c):
    average = total / n if n else 0
    return average + c * prior * math.sqrt(parent_n) / (1 + n)


def results_from(result, t, depth):
    return [result * (-1) ** k for k in range(t, t + depth + 1)]


def loss(value, result, probabilities, visit_shares):
    policy = -sum(share * math.log(p)
                  for share, p in zip(visit_shares, probabilities) if share)
    return (result - value) ** 2 + policy
