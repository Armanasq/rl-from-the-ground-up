"""Exercises of chapter 11. Fill in the functions, then run   python exercise.py"""
import sys


def update(q, state, action, reward, next_state, terminated, alpha, gamma):
    """One Q-learning update, in place. q is {state: [value of each action]} and has no entry for an end."""
    raise NotImplementedError


def double_update(q, other, state, action, reward, next_state, terminated, alpha, gamma):
    """One update of Double Q-learning, in place, for the table q. The table other is not changed.

    q chooses the best next action and other says what it is worth.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # update: 2 + 0.3 (1 + 0.9 x 5 - 2) = 3.05; at an end 2 + 0.3 (1 - 2) = 1.7
    # double: q prefers action 1 in t, other gives it 2: 2 + 0.3 (1 + 0.9 x 2 - 2) = 2.24
    for name, arguments, want in (("update", ("s", 0, 1.0, "t", False, 0.3, 0.9), 3.05), ("update", ("s", 0, 1.0, None, True, 0.3, 0.9), 1.7),
                                  ("double_update", ("s", 0, 1.0, "t", False, 0.3, 0.9), 2.24), ("double_update", ("s", 0, 1.0, None, True, 0.3, 0.9), 1.7)):
        q, other = {"s": [2.0, 0.0], "t": [1.0, 5.0]}, {"s": [9.0, 9.0], "t": [8.0, 2.0]}
        try:
            getattr(module, name)(*((q,) if name == "update" else (q, other)), *arguments)
            got = q["s"][0]
        except (NotImplementedError, KeyError) as problem:
            got = None if isinstance(problem, NotImplementedError) else f"KeyError {problem}"
        if not isinstance(got, float) or abs(got - want) > 1e-9 or other != {"s": [9.0, 9.0], "t": [8.0, 2.0]}:
            problems.append(f"{name}: got {'nothing yet' if got is None else got}, expected {want}" + (", and the other table was changed" if other["s"] != [9.0, 9.0] else ""))
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
