"""Solutions of exercise.py. The text prints them, validate.py checks them."""
import math


def one_move(new_log, old_log, gain, clip=0.2):
    ratio = math.exp(new_log - old_log)
    cut = min(max(ratio, 1 - clip), 1 + clip)
    if ratio * gain <= cut * gain:
        return ratio * gain, gain
    return cut * gain, 0


def normalise(gains):
    mean = sum(gains) / len(gains)
    scatter = math.sqrt(sum((g - mean) ** 2 for g in gains) / (len(gains) - 1))
    return [(g - mean) / scatter for g in gains]


def step_size(first, update, updates):
    return first * (1 - update / updates)
