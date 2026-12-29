"""Solutions of exercise.py. validate.py checks them; the text prints them."""
import math


def softmax(h):
    e = [math.exp(x - max(h)) for x in h]
    return [x / sum(e) for x in e]


def knob_slopes(p, q):
    average = sum(a * b for a, b in zip(p, q))
    return [a * (b - average) for a, b in zip(p, q)]


def slope_from_steps(steps, gamma):
    slopes, later = {}, 0
    for t in reversed(range(len(steps))):
        state, action, reward, p = steps[t]
        later = reward + gamma * later
        for b in (0, 1):
            slopes[state, b] = slopes.get((state, b), 0) + gamma ** t * later * ((b == action) - p[b])
    return slopes
