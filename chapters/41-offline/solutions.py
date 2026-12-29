"""Solutions of exercise.py. validate.py checks them; the text prints them."""
import math


def scaled(total, random, expert):
    return 100 * (total - random) / (expert - random)


def coverage(wanted, logged):
    ratio = lambda w, b: w / b if b > 0 else math.inf
    return max(ratio(w, b) for w, b in zip(wanted, logged) if w > 0)


def careful_choice(averages, visits, width):
    seen = [i for i, n in enumerate(visits) if n > 0]
    return max(seen, key=lambda i: averages[i] - width / math.sqrt(visits[i]))
