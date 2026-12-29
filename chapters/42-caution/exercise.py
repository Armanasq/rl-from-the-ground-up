"""Exercises of chapter 42. Fill in the functions, then run   python exercise.py"""
import math
import sys


def allowed(records, keep):
    """records[i] says how often the log has action i. Return the list of the actions that have at least one record and at least
    the share `keep` of the records of the most frequent action."""
    raise NotImplementedError


def cql_slopes(q, action, alpha):
    """The slope of alpha * (ln sum exp q - q[action]) with respect to every entry of q, as a list."""
    raise NotImplementedError


def penalty(policy, share):
    """The sum over the actions of policy^2 / share, minus 1. It is infinite if the policy uses an action with share 0."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    for name, arguments, want in (("allowed", ([90, 9, 1, 0], 0.1), [0, 1]), ("allowed", ([90, 9, 1, 0], 0.0), [0, 1, 2]), ("allowed", ([4, 5, 5], 1.0), [1, 2]),
                                  ("cql_slopes", ([0.0, 0.0], 0, 1.0), [-0.5, 0.5]), ("cql_slopes", ([math.log(3), 0.0], 1, 2.0), [1.5, -1.5]),
                                  ("penalty", ([0.5, 0.5], [0.8, 0.2]), 0.5625), ("penalty", ([0.3, 0.7], [0.3, 0.7]), 0.0), ("penalty", ([0.0, 1.0], [1.0, 0.0]), math.inf)):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        except ZeroDivisionError:
            got = "a division by zero"
        numbers = lambda x: x if isinstance(x, list) else [x]
        same = not isinstance(got, str) and len(numbers(got)) == len(numbers(want)) and all(a == b or abs(a - b) < 1e-9 for a, b in zip(numbers(got), numbers(want)))
        if not same:
            problems.append(f"{name}{arguments}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
