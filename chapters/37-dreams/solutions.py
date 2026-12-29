"""The solution of exercise 2, printed in the text."""
import math


def price(q, p):
    return sum(a * math.log(a / b) for a, b in zip(q, p) if a > 0)


def bound(prior, chance, q):
    painted = sum(a * math.log(c) for a, c in zip(q, chance) if a > 0)
    return painted - price(q, prior)


def dream_returns(rewards, values, gamma, lam):
    out = [values[-1]]
    for reward, value in zip(reversed(rewards), reversed(values[1:])):
        out.append(reward + gamma * ((1 - lam) * value + lam * out[-1]))
    return out[:0:-1]
