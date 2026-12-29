"""Solutions of exercise.py. validate.py checks them; the text prints them."""


def double_target(network, copy, reward, terminated, gamma):
    if terminated:
        return reward
    best = network.index(max(network))
    return reward + gamma * copy[best]


def dueling(value, advantages):
    mean = sum(advantages) / len(advantages)
    return [value + a - mean for a in advantages]
