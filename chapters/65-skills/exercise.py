"""Exercises of chapter 65. Fill in the functions, then run   python exercise.py"""
import sys


def long_target(rewards, value_after, gamma):
    """The target for a plan that took len(rewards) moves with these rewards and ended in a place worth value_after."""
    raise NotImplementedError


def arrival(chance, gamma):
    """A plan waits before a door that opens in each move with `chance`. The expected discount gamma^k, where k is the
    number of moves until it opens."""
    raise NotImplementedError


def skill_reward(presences):
    """presences: for one place, the share of time that each skill spends there. All skills are used equally often.

    Returns for each skill the reward ln q(skill | place) - ln p(skill).
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    cases = (("long_target", ([-1, -1, 3], 8, 0.5), 0.25),              # -1 - 0.5 + 0.75 + 0.125 x 8
             ("long_target", ([1], 10, 0.9), 10),                       # one move is an ordinary target
             ("arrival", (1, 0.9), 0.9),
             ("arrival", (0.5, 0.8), 2 / 3),                            # x = 0.8 (0.5 + 0.5 x), so 0.6 x = 0.4
             ("skill_reward", ([0.3, 0.1],), [0.4054651, -0.6931472]),  # ln(0.75 / 0.5), ln(0.25 / 0.5)
             ("skill_reward", ([0.2, 0.2, 0.2],), [0, 0, 0]))
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = None
        pairs = zip(got, want) if isinstance(want, list) and got is not None else [(got, want)]
        if got is None or any(abs(a - b) > 1e-6 for a, b in pairs):
            problems.append(f"{name}{given}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
