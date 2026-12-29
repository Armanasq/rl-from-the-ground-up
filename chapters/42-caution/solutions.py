"""Solutions of exercise.py. validate.py checks them; the text prints them."""
import math


def allowed(records, keep):
    return [i for i, n in enumerate(records) if n > 0 and n >= keep * max(records)]


def cql_slopes(q, action, alpha):
    z = [math.exp(x - max(q)) for x in q]
    return [alpha * (p / sum(z) - (i == action)) for i, p in enumerate(z)]


def penalty(policy, share):
    if any(p > 0 and b == 0 for p, b in zip(policy, share)):
        return math.inf
    return sum(p * p / b for p, b in zip(policy, share) if p > 0) - 1
