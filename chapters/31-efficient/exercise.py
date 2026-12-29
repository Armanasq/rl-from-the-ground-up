"""Exercise 3 of chapter 31. Fill in the four functions and run this file. The expected numbers were computed by hand."""
import math
import sys


def asked_target(reward, terminated, values, who, log_p, alpha, gamma):
    """The target of soft actor-critic with several critics.

    values: what each critic says about the next action. who: the numbers of the critics that are asked, for example [0, 3]."""


def layer_norm(xs):
    """The numbers of one input, shifted and scaled so that their average is 0 and their average square is 1."""


def moves_within(time, move, update, updates):
    """How many moves fit into `time`, if a move takes `move`, an update takes `update`, and `updates` updates follow every move."""


def difference(a, b):
    """The difference of the averages of two lists of results, a minus b, and its standard error. Use n - 1 in the variances."""


def close(x, y):
    try:
        return math.isclose(x, y, abs_tol=1e-6)
    except TypeError:
        return False


def grade(module):
    wrong = []
    # critics 0 and 2 say 5 and 6, the smaller one is 5. 5 + 0.5 * 2 = 6, then 1 + 0.9 * 6
    if not close(module.asked_target(1, False, [5, 3, 6], [0, 2], -2, 0.5, 0.9), 6.4):
        wrong.append("asked_target for critics 0 and 2")
    if not close(module.asked_target(1, True, [5, 3, 6], [0, 2], -2, 0.5, 0.9), 1):
        wrong.append("asked_target after a real end")
    # average 3, squares 4, 0, 4 with the average 8/3
    found = module.layer_norm([1, 3, 5])
    if not (found and len(found) == 3 and all(close(x, y) for x, y in zip(found, (-math.sqrt(1.5), 0, math.sqrt(1.5))))):
        wrong.append("layer_norm of 1, 3, 5")
    # every move costs 10 + 4 * 1
    if module.moves_within(20_000, 10, 1, 4) != 1428:
        wrong.append("moves_within for 4 updates")
    # averages 2 and 5. Variances 1 and 4, divided by 3 each
    found = module.difference([1, 2, 3], [3, 5, 7])
    if not (found and close(found[0], -3) and close(found[1], math.sqrt(5 / 3))):
        wrong.append("difference of 1, 2, 3 and 3, 5, 7")
    return wrong


if __name__ == "__main__":
    problems = grade(sys.modules[__name__])
    print("all right" if not problems else "not yet: " + "; ".join(problems))
