"""Exercises of chapter 06. Fill in the functions, then run   python exercise.py"""
import sys


def state_value(choices, q):
    """The value of a state from the policy's probabilities {action: p} and the action values {action: q}.

    Actions that are missing in `choices` have probability 0.
    """
    raise NotImplementedError


def average_returns(episodes, gamma):
    """Estimate the value of every room from recorded runs.

    An episode is a list of (room, reward): the room before a move and the reward of the move.
    Average, for each room, the discounted returns that followed every visit to it. Return {room: average}.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    runs = [[("A", -1), ("B", -1), ("A", -1), ("C", 3)], [("B", -1), ("C", 3)]]
    # gamma 0.5, run 1 from the back: C 3, A -1 + 1.5 = 0.5, B -1 + 0.25 = -0.75, A -1 - 0.375 = -1.375; run 2: C 3, B 0.5
    for name, arguments, want in (("state_value", ({"up": 0.25, "down": 0.75}, {"up": 2, "down": 6, "left": 100}), 5.0),
                                  ("average_returns", (runs, 0.5), {"A": -0.4375, "B": -0.125, "C": 3.0}),
                                  ("average_returns", (runs, 1), {"A": 1.0, "B": 1.5, "C": 3.0})):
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
