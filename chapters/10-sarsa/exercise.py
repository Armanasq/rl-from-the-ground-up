"""Exercises of chapter 10. Fill in the functions, then run   python exercise.py"""
import sys


def sarsa_update(q, step, alpha, gamma):
    """One Sarsa update of the table q, in place. A step is (state, action, reward, next state, next action, terminated)."""
    raise NotImplementedError


def softmax_value(values, temperature):
    """The average of the action values, if an action with value x is taken with probability proportional to exp(x / temperature).

    `values` is a list. It must also work for values like -1000.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    q = lambda: {"s": {"l": 1.0, "r": 2.0}, "t": {"l": 10.0, "r": 4.0}}
    # 2 + 0.5 (1 + 0.5 x 4 - 2) = 2.5; at an end 2 + 0.5 (1 - 2) = 1.5
    # values 0 and T ln 3 are taken with 1/4 and 3/4
    from math import log
    for name, arguments, want in (("sarsa_update", (("s", "r", 1, "t", "r", False), 0.5, 0.5), 2.5), ("sarsa_update", (("s", "r", 1, None, None, True), 0.5, 0.5), 1.5),
                                  ("softmax_value", ([0.0, 2 * log(3)], 2.0), 1.5 * log(3)), ("softmax_value", ([-1000.0, -1000.0], 1.0), -1000.0)):
        try:
            if name == "sarsa_update":
                table = q()
                module.sarsa_update(table, *arguments)
                got = table["s"]["r"]
            else:
                got = module.softmax_value(*arguments)
        except (NotImplementedError, ZeroDivisionError, OverflowError) as problem:
            got = None if isinstance(problem, NotImplementedError) else type(problem).__name__
        if not isinstance(got, (int, float)) or abs(got - want) > 1e-9:
            problems.append(f"{name}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
