"""Solutions of exercise.py. The text prints them, validate.py checks them."""
import math


def divergence(p, q):
    return sum(a * math.log(a / b) for a, b in zip(p, q) if a > 0)


def gain(visits, new, advantage):
    return sum(visits[s] * sum(p * a for p, a in zip(new[s], advantage[s])) for s in visits)


def line_search(try_step, delta, tries=10):
    for k in range(tries):
        better, kl = try_step(0.5 ** k)
        if better > 0 and kl <= delta:
            return 0.5 ** k
    return 0
