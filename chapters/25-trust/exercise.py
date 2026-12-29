"""Exercises of chapter 25. Fill in the functions, then run   python exercise.py"""
import math
import sys


def divergence(p, q):
    """KL(p, q) for two lists of probabilities. A probability of 0 in p contributes nothing."""
    raise NotImplementedError


def gain(visits, new, advantage):
    """The performance difference lemma. All three are dictionaries with the states as keys.

    visits[s]: how often the new policy is in s, new[s]: its probabilities, advantage[s]: the advantages under the old policy.
    """
    raise NotImplementedError


def line_search(try_step, delta, tries=10):
    """try_step(size) returns (forecast gain, KL divergence) for a share `size` of the full step.

    Return the first size out of 1, 1/2, 1/4, ... with a positive gain and a divergence of at most delta, or 0 if there is none.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    tidy = lambda x: round(x, 9)
    # a step of size x gains 6x - 10x^2 and costs 0.2 x^2. The full step loses, half of it gains 0.5 and costs 0.05
    walk = lambda x: (6 * x - 10 * x ** 2, 0.2 * x ** 2)
    for name, call, want in (("divergence", lambda: module.divergence([0.5, 0.5], [0.75, 0.25]), 0.5 * math.log(4 / 3)),
                             ("divergence", lambda: module.divergence([0, 1], [0.5, 0.5]), math.log(2)),
                             ("gain", lambda: module.gain({"A": 2, "B": 0.5}, {"A": [0.25, 0.75], "B": [1, 0]}, {"A": [3, -1], "B": [-4, 2]}), -2),
                             ("line_search", lambda: module.line_search(walk, 1), 0.5), ("line_search", lambda: module.line_search(walk, 0.02), 0.25),
                             ("line_search", lambda: module.line_search(lambda x: (-x, 0), 1), 0)):
        try:
            got = tidy(call())
        except NotImplementedError:
            got = "nothing yet"
        except ValueError:
            got = "the logarithm of 0. Leave out the terms with p = 0"
        if got != (want if isinstance(want, str) else tidy(want)):
            problems.append(f"{name}: got {got}, expected {tidy(want)}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
