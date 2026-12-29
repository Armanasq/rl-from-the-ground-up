"""Exercises of chapter 35. Fill in the functions, then run   python exercise.py"""
import sys


def split(means, variances):
    """Two numbers for one place: the variance of the world and the variance that comes from a lack of data.

    means[i] and variances[i] are what member i predicts. Divide by the number of members in both parts.
    """
    raise NotImplementedError


def dream_length(policy, model, gamma):
    """The number of imagined steps with the smallest possible error.

    Start with 0 steps. One more step is worth it as long as gamma ** steps * policy is larger than model.
    Return None if it is always worth it.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # members 1, 3, 5 with variances 0, 1, 2: average variance 1, and (4 + 0 + 4) / 3 between the means
    # 0.4, 0.2, 0.1, 0.05: with a model error of 0.1 the third number is no longer larger, so 2 steps
    for name, call, want in (("split", lambda: [round(float(x), 9) for x in module.split([1, 3, 5], [0, 1, 2])], [1, round(8 / 3, 9)]),
                             ("split", lambda: [round(float(x), 9) for x in module.split([2, 2], [0.5, 0.5])], [0.5, 0]),
                             ("dream_length", lambda: module.dream_length(0.4, 0.1, 0.5), 2),
                             ("dream_length", lambda: module.dream_length(0.1, 0.3, 0.9), 0),
                             ("dream_length", lambda: module.dream_length(0.1, 0, 0.9), None)):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
