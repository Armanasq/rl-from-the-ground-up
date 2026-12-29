"""Exercises of chapter 20. Fill in the functions, then run   python exercise.py"""
import math
import sys


def softmax(h):
    """Turn a list of preferences into a list of probabilities."""
    raise NotImplementedError


def knob_slopes(p, q):
    """The slope of the average pay for each preference, in a single decision.

    p has the probabilities and q the values of the actions. The slope for action b is p[b] times (q[b] minus the average).
    """
    raise NotImplementedError


def slope_from_steps(steps, gamma):
    """What one run says about the slopes in a world with two actions, as a dictionary {(state, action): slope}.

    steps is a list of (state, action, reward, p), where p holds the two probabilities the policy had in that state.
    Each step contributes gamma ** t times its return from t on, times the slopes of ln p[action].
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    tidy = lambda x: {k: round(v, 9) for k, v in x.items() if round(v, 9) != 0} if isinstance(x, dict) else [round(v, 9) for v in x]
    # returns from the back with 0.5: 4, then 2 + 0.5 x 4 = 4. The second step counts 0.5 x 4 = 2
    two = [("A", 0, 2, [0.5, 0.5]), ("B", 1, 4, [0.25, 0.75])]
    for name, call, want in (("softmax", lambda: module.softmax([0, math.log(3)]), [0.25, 0.75]), ("softmax", lambda: module.softmax([1000, 1000]), [0.5, 0.5]),
                             ("knob_slopes", lambda: module.knob_slopes([0.25, 0.75], [3, 1]), [0.375, -0.375]), ("knob_slopes", lambda: module.knob_slopes([0.5, 0.25, 0.25], [2, 2, 2]), [0, 0, 0]),
                             ("slope_from_steps", lambda: module.slope_from_steps(two, 0.5), {("A", 0): 2, ("A", 1): -2, ("B", 0): -0.5, ("B", 1): 0.5}),
                             ("slope_from_steps", lambda: module.slope_from_steps([("A", 0, 1, [0.5, 0.5])] * 2, 1), {("A", 0): 1.5, ("A", 1): -1.5})):
        try:
            got = tidy(call())
        except NotImplementedError:
            got = "nothing yet"
        except OverflowError:
            got = "a number that is too large. Subtract the largest preference first"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
