"""Exercises of chapter 08. Fill in the functions, then run   python exercise.py"""
import sys


def first_visits(episode):
    """The undiscounted return after the first visit to each state, as {state: return}.

    An episode is a list of (state, reward): the state before a step and the reward of the step.
    """
    raise NotImplementedError


def weighted_average(runs, target, behaviour):
    """Estimate the value of a target policy from runs of another one, with weighted importance sampling.

    A run is (steps, result) with steps a list of (state, action). Both policies are {state: {action: probability}},
    and an action that is missing has probability 0. Return 0 if no run counts.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    coin, mostly = {"a": {"l": 0.5, "r": 0.5}}, {"a": {"l": 0.75, "r": 0.25}}
    # weights: l 0.75/0.5 = 1.5, r 0.25/0.5 = 0.5, l and r 0.75; results 4, 0, 2: (6 + 0 + 1.5) / 2.75
    runs = [([("a", "l")], 4), ([("a", "r")], 0), ([("a", "l"), ("a", "r")], 2)]
    for name, arguments, want in (("first_visits", ([("A", -1), ("B", -1), ("A", -1), ("C", 3)],), {"A": 0, "B": 1, "C": 3}),
                                  ("weighted_average", (runs, mostly, coin), 7.5 / 2.75),
                                  ("weighted_average", (runs[1:2], {"a": {"l": 1.0}}, coin), 0)):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = None
        pairs = [(got, want)] if not isinstance(want, dict) else [((got or {}).get(k), v) for k, v in want.items()]
        if any(g is None or abs(g - w) > 1e-9 for g, w in pairs):
            problems.append(f"{name}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
