"""Exercises of chapter 22. Fill in the functions, then run   python exercise.py"""
import math
import sys


def td_error(reward, value, next_value, terminated, gamma):
    """How much better a move went than the critic expected. After a real end there is no next value."""
    raise NotImplementedError


def step(h, v, state, action, reward, next_state, terminated, alpha, beta, gamma):
    """One move of actor-critic. Changes h and v in place and returns nothing.

    h is a dictionary {state: list of preferences}, v a dictionary {state: value}. Both use the same TD error.
    """
    raise NotImplementedError


def best_policy(q, bonus):
    """The probabilities that make the average of q plus bonus times the entropy as large as possible, for one state."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []

    def moved(terminated):
        h, v = {"A": [0, 0], "B": [0, 0]}, {"A": 2, "B": 4}
        module.step(h, v, "A", 1, 1, "B", terminated, 0.1, 0.5, 1)
        return [*h["A"], *h["B"], v["A"], v["B"]]

    tidy = lambda x: [round(y, 9) for y in x] if isinstance(x, list) else round(x, 9)
    # the errors of the two steps are 1 + 4 - 2 = 3 and 1 - 2 = -1. A preference moves by 0.1 x error x 0.5
    for name, call, want in (("td_error", lambda: module.td_error(-1, 2, 5, False, 0.9), 1.5), ("td_error", lambda: module.td_error(-1, 2, 5, True, 0.9), -3),
                             ("step", lambda: moved(False), [-0.15, 0.15, 0, 0, 3.5, 4]), ("step", lambda: moved(True), [0.05, -0.05, 0, 0, 1.5, 4]),
                             ("best_policy", lambda: module.best_policy([3, 1], 2 / math.log(3)), [0.75, 0.25]), ("best_policy", lambda: module.best_policy([1000, 1000], 0.1), [0.5, 0.5])):
        try:
            got = tidy(call())
        except NotImplementedError:
            got = "nothing yet"
        except OverflowError:
            got = "a number that is too large. Subtract the largest value first"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
