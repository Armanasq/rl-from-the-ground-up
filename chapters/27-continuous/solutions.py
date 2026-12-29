"""Solutions of the exercises of chapter 27."""
import math


def cost_of_gain(k, q, r, gamma):
    return (q + r * k ** 2) / (1 - gamma * (1 - k) ** 2)


def log_density(a, mean, std):
    return sum(-0.5 * ((x - m) / s) ** 2 - math.log(s) - 0.5 * math.log(2 * math.pi)
               for x, m, s in zip(a, mean, std))


def log_squashed(u, mean, std):
    slope = sum(2 * (math.log(2) - abs(x) - math.log1p(math.exp(-2 * abs(x)))) for x in u)
    return log_density(u, mean, std) - slope


def to_motor(a, low, high):
    return low + (a + 1) / 2 * (high - low)
