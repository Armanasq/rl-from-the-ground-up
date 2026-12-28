"""Solutions of exercise.py. validate.py checks them; the text prints them."""
from math import exp


def sarsa_update(q, step, alpha, gamma):
    state, action, reward, new, next_action, terminated = step
    target = reward + (0 if terminated else gamma * q[new][next_action])
    q[state][action] += alpha * (target - q[state][action])


def softmax_value(values, temperature):
    top = max(values)
    weights = [exp((x - top) / temperature) for x in values]
    return sum(w * x for w, x in zip(weights, values)) / sum(weights)
