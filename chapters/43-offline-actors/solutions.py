"""Solutions of exercise.py. validate.py checks them; the text prints them."""
import math


def best_mixture(peak, logged, trust):
    return (trust * peak + logged) / (trust + 1)


def expectile(values, tau):
    low, high = min(values), max(values)
    for _ in range(100):
        m = (low + high) / 2
        up = tau * sum(v - m for v in values if v > m)
        down = (1 - tau) * sum(m - v for v in values if v < m)
        low, high = (m, high) if up > down else (low, m)
    return m


def weights(advantages, beta, largest=100.0):
    return [min(math.exp(beta * a), largest) for a in advantages]
