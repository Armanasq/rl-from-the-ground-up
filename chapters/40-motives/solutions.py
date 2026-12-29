"""Solutions of exercise.py. validate.py checks them; the text prints them."""
import math


def soft_choice(values, care):
    top = max(values)
    parts = [math.exp((v - top) / care) for v in values]
    return [p / sum(parts) for p in parts]


def shaped(reward, here, there, gamma):
    return reward + gamma * (there or 0) - here


def doubt(copy, expert):
    return copy / (copy + expert)
