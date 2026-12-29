"""Exercise 2 of chapter 37. Fill in the three functions, then run   python exercise.py   Only plain Python is needed.

A note takes one of several values. Lists have one entry for each value.
"""
import math


def price(q, p):
    """How much the distribution q costs if p was expected: the sum of q ln(q / p). Entries with q = 0 cost nothing."""
    raise NotImplementedError


def bound(prior, chance, q):
    """The evidence lower bound of a picture. chance[z] is the probability of the picture if the note is z."""
    raise NotImplementedError


def dream_returns(rewards, values, gamma, lam):
    """The lambda-return of every step of a dream. rewards[t] is paid for the step from t to t + 1.

    values has one entry more than rewards: the critic's opinion of the first state, the second, ... and of the last."""
    raise NotImplementedError


def grade(m):
    """Compare with numbers worked out by hand. Returns a list of problems, empty if all is well."""
    close = lambda a, b: abs(a - b) < 1e-4
    problems = []
    if not (close(m.price([0.5, 0.5], [0.2, 0.8]), 0.223144) and close(m.price([1, 0], [0.2, 0.8]), 1.609438)):
        problems.append("price: (0.5, 0.5) against (0.2, 0.8) costs 0.2231, and (1, 0) costs ln 5 = 1.6094")
    if not (close(m.bound([0.2, 0.8], [0.9, 0.3], [0.5, 0.5]), -0.877810) and close(m.bound([0.2, 0.8], [0.9, 0.3], [3 / 7, 4 / 7]), math.log(0.42))):
        problems.append("bound: for the lamp of the text it is -0.8778 with q = (0.5, 0.5), and ln 0.42 with the best q")
    if [round(x, 6) for x in m.dream_returns([0, 1], [9, 2, 4], 0.5, 0.5)] != [1.25, 3.0]:
        problems.append("dream_returns: rewards 0, 1 and values 9, 2, 4 with gamma = lambda = 0.5 give 1.25 and 3")
    return problems


if __name__ == "__main__":
    import sys
    try:
        found = grade(sys.modules[__name__])
    except NotImplementedError:
        raise SystemExit("One of the functions is still empty.")
    print("\n".join(found) or "All three functions are right.")
