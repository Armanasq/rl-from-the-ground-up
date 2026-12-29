"""Solutions of exercise.py. validate.py checks them; the text prints them."""
from math import exp


def best_policy(p, r, beta):
    top = max(r)
    weights = [a * exp((b - top) / beta) for a, b in zip(p, r)]
    return [w / sum(weights) for w in weights]


def clipped_slope(ratio, gain, clip=0.2):
    beyond = ratio > 1 + clip if gain > 0 else ratio < 1 - clip
    return 0.0 if beyond else gain


def token_pay(score, new, first, beta):
    pay = [-beta * (a - b) for a, b in zip(new, first)]
    pay[-1] += score
    return pay
