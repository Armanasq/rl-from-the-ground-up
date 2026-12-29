"""Exercises of chapter 48. Fill in the functions, then run   python exercise.py"""
import sys
from math import isclose


def best_policy(p, r, beta):
    """p: probabilities of the reference, r: scores, both lists. Return the list of probabilities with the highest average of r minus beta times its distance to p.

    It has to work for scores like 1000 too.
    """
    raise NotImplementedError


def clipped_slope(ratio, gain, clip=0.2):
    """The derivative of min(ratio * gain, clipped ratio * gain) for the ratio."""
    raise NotImplementedError


def token_pay(score, new, first, beta):
    """What each token of an answer is paid. new and first are lists: the logarithms of the probabilities of the tokens under the writer and under the reference."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # scores of ln 3 and 0 with beta 1 turn 1/4 and 3/4 into 3/4 : 3/4; with beta 1/2 into 9/4 : 3/4
    cases = [("best_policy", ([0.25, 0.75], [1.0986122886681098, 0.0], 1.0), [0.5, 0.5]), ("best_policy", ([0.25, 0.75], [1.0986122886681098, 0.0], 0.5), [0.75, 0.25]),
             ("best_policy", ([0.5, 0.5], [1000.0, 1000.0], 0.1), [0.5, 0.5]), ("best_policy", ([0.2, 0.3, 0.5], [7.0, 7.0, 7.0], 2.0), [0.2, 0.3, 0.5]),
             ("clipped_slope", (1.1, 2.0), 2.0), ("clipped_slope", (1.3, 2.0), 0.0), ("clipped_slope", (0.7, 2.0), 2.0), ("clipped_slope", (1.3, -2.0), -2.0), ("clipped_slope", (0.7, -2.0), 0.0),
             ("token_pay", (2.0, [-0.5, -0.1], [-1.0, -0.3], 1.0), [-0.5, 1.8]), ("token_pay", (3.0, [-1.0], [-1.0], 5.0), [3.0])]
    for name, given, want in cases:
        want = want if isinstance(want, list) else [want]
        try:
            got = getattr(module, name)(*given)
            got = list(got) if isinstance(got, (list, tuple)) else [got]
        except NotImplementedError:
            got = []
        except (OverflowError, ZeroDivisionError, ValueError) as error:
            got = [type(error).__name__]
        if len(got) != len(want) or not all(isinstance(g, (int, float)) and isclose(g, w, abs_tol=1e-6) for g, w in zip(got, want)):
            problems.append(f"{name}{given}: got {got or 'nothing yet'}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
