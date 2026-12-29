"""Exercises of chapter 24. Fill in the functions, then run   python exercise.py"""
import sys


def gae(rewards, values, terminated, truncated, gamma, lam):
    """The advantages of one robot's rollout, as a list. values has one entry more than rewards."""
    raise NotImplementedError


def leaks(advantages):
    """Does a function with the arguments of gae() let one run speak about the one before? True or False.

    Compute the advantages of a rollout with an end in it, change what comes after the end, and compute them again.
    """
    raise NotImplementedError


def reach(gamma, lam, share):
    """After how many steps does the weight of a TD error fall below `share`? The smallest such whole number."""
    raise NotImplementedError


def _broken(kind):
    def advantages(rewards, values, terminated, truncated, gamma, lam):
        credit, result = 0, []
        for t in reversed(range(len(rewards))):
            error = rewards[t] + (0 if terminated[t] else gamma * values[t + 1]) - values[t]
            stop = {"right": terminated[t] or truncated[t], "clock leaks": terminated[t], "both leak": False}[kind]
            credit = error + (0 if stop else gamma * lam * credit)
            result.append(credit)
        return result[::-1]
    return advantages


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems, no, yes = [], False, True
    tidy = lambda x: [round(float(y), 6) for y in x] if isinstance(x, (list, tuple)) else x
    # rooms 17, 18, 19 of chapter 12, then the three robots of the text
    for name, call, want in (("gae", lambda: module.gae([0, 0, 1], [0.2, 0.3, 0.6, 5], [no, no, yes], [no] * 3, 1, 0.5), [0.35, 0.5, 0.4]),
                             ("gae", lambda: module.gae([-1, -1, -1], [2, 4, 6, 8], [no] * 3, [no] * 3, 0.5, 0.5), [-1.6875, -2.75, -3]),
                             ("gae", lambda: module.gae([-1, -10, 0], [4, 6, 9, 2], [no, yes, no], [no] * 3, 0.5, 0.5)[:2], [-6, -16]),
                             ("gae", lambda: module.gae([-1, -1, 0], [6, 8, 2, 4], [no] * 3, [no, yes, no], 0.5, 0.5)[:2], [-5, -8]),
                             ("leaks", lambda: module.leaks(_broken("right")), no), ("leaks", lambda: module.leaks(_broken("both leak")), yes), ("leaks", lambda: module.leaks(_broken("clock leaks")), yes),
                             ("reach", lambda: module.reach(1, 0.5, 0.2), 3), ("reach", lambda: module.reach(0.8, 0.5, 0.2), 2)):
        try:
            got = tidy(call())
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
