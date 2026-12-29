"""One way to fill exercise.py."""
import numpy as np


def run_weights(target, driver):
    return np.cumprod(target / driver)


def one_correction(value, ratio, reward, gamma, rest, q):
    return value + ratio * (reward + gamma * rest - q)


def effective_runs(weights):
    return weights.sum() ** 2 / (weights ** 2).sum()
