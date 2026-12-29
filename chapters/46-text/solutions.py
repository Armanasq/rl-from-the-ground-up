"""Solutions of exercise.py. validate.py checks them; the text prints them."""
from math import exp


def next_token(numbers, temperature):
    top = max(numbers)
    if temperature == 0:
        return [float(i == numbers.index(top)) for i in range(len(numbers))]
    e = [exp((x - top) / temperature) for x in numbers]
    return [x / sum(e) for x in e]


def answer_probability(rows, tokens, first):
    p = 1.0
    for t in range(first, len(tokens)):
        p *= rows[t - 1][tokens[t]]
    return p
