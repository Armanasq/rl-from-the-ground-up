"""Solutions of exercise 3 of chapter 31."""
import math


def asked_target(reward, terminated, values, who, log_p, alpha, gamma):
    return reward + (0 if terminated else gamma * (min(values[i] for i in who) - alpha * log_p))


def layer_norm(xs):
    mean = sum(xs) / len(xs)
    spread = math.sqrt(sum((x - mean) ** 2 for x in xs) / len(xs))
    return [(x - mean) / spread for x in xs]


def moves_within(time, move, update, updates):
    return int(time // (move + updates * update))


def difference(a, b):
    means = [sum(x) / len(x) for x in (a, b)]
    parts = [sum((y - m) ** 2 for y in x) / (len(x) - 1) / len(x) for x, m in zip((a, b), means)]
    return means[0] - means[1], math.sqrt(sum(parts))
