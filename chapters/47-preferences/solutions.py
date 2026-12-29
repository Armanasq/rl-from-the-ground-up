"""Solutions of exercise.py. validate.py checks them; the text prints them."""
from math import exp, log1p


def loss_and_slopes(better, worse):
    gap = better - worse
    wrong = 1 / (1 + exp(gap)) if gap < 0 else exp(-gap) / (1 + exp(-gap))      # the chance that the worse one is preferred
    loss = log1p(exp(-gap)) if gap > 0 else -gap + log1p(exp(gap))
    return loss, -wrong, wrong


def fit(wins, rounds=5000, rate=0.1):
    u = [0.0] * len(wins)
    for _ in range(rounds):
        for i in range(len(u)):
            won = sum(wins[i])
            expected = sum((wins[i][j] + wins[j][i]) / (1 + exp(u[j] - u[i])) for j in range(len(u)))
            u[i] += rate * (won - expected)
    return [x - u[0] for x in u]
