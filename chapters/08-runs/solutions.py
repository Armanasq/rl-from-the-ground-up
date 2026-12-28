"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def first_visits(episode):
    found, later = {}, 0
    for state, reward in reversed(episode):
        later += reward
        found[state] = later
    return found


def weighted_average(runs, target, behaviour):
    total = weights = 0.0
    for steps, result in runs:
        w = 1.0
        for state, action in steps:
            w *= target[state].get(action, 0) / behaviour[state][action]
        total += w * result
        weights += w
    return total / weights if weights else 0
