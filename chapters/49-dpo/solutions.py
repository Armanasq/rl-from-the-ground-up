"""One way to solve the exercises of chapter 49."""
from math import exp, log, log1p


def pair_loss(new_w, new_l, first_w, first_l, beta):
    x = beta * (sum(new_w) - sum(first_w) - sum(new_l) + sum(first_l))
    return log1p(exp(-x)) if x > 0 else log1p(exp(x)) - x           # -ln sigmoid(x) without overflow


def pair_force(gap, beta):
    x = beta * gap
    return beta / (1 + exp(x)) if x < 0 else beta * exp(-x) / (1 + exp(-x))


def hidden_scores(p, q, beta):
    moved = [log(b / a) for a, b in zip(p, q)]
    return [beta * (m - moved[0]) for m in moved]
