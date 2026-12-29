"""Exercises of chapter 34. Fill in the functions, then run   python exercise.py"""
import sys


def promise(model, reward, state, plan, gamma):
    """The discounted sum of rewards that the model promises for one plan.

    model(state, action) gives the next state, reward(state, action) what the move pays. The first move counts in full.
    """
    raise NotImplementedError


def refit(plans, scores, keep):
    """One round of the cross-entropy method, without the drawing.

    plans is a list of plans, each a list of numbers. Take the `keep` plans with the highest scores and return two lists,
    the mean and the standard deviation of every move (divide by the number of plans that were kept).
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    double, pay = lambda s, a: 2 * s + a, lambda s, a: s - a
    # states 1, 3, 5: the rewards are 1 - 1 = 0, 3 - (-1) = 4 and 5 - 0 = 5, with gamma 0.5 that is 0 + 2 + 1.25
    # the best two plans are [1, 4] and [3, 4]: means 2 and 4, deviations 1 and 0
    for name, call, want in (("promise", lambda: module.promise(double, pay, 1, [1, -1, 0], 0.5), 3.25),
                             ("promise", lambda: module.promise(double, pay, 1, [1, -1, 0], 1), 9),
                             ("refit", lambda: [[round(float(x), 9) for x in part] for part in module.refit([[1, 4], [9, 9], [3, 4]], [5, 1, 7], 2)], [[2, 4], [1, 0]]),
                             ("refit", lambda: [[round(float(x), 9) for x in part] for part in module.refit([[1], [2], [6]], [0, 0, 3], 1)], [[6], [0]])):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
