"""Exercises of chapter 09. Fill in the functions, then run   python exercise.py"""
import sys


def learn(v, steps, alpha, gamma):
    """TD(0) on the table v, in place. A step is (state, reward, next state, terminated, truncated).

    v has no entry for an end. A run that the clock has stopped is not at an end.
    """
    raise NotImplementedError


def errors(v, steps, gamma):
    """The TD errors of a run, all computed with the same table v."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # a: 0 + 0.5 (1 + 0.5 x 4 - 0) = 1.5; b: 4 + 0.5 (2 - 4) = 3
    ended, cut = [("a", 1, "b", False, False), ("b", 2, "end", True, False)], [("a", 1, "b", False, True)]
    for name, steps, want in (("learn", ended, {"a": 1.5, "b": 3.0}), ("learn", cut, {"a": 1.5, "b": 4.0}), ("errors", ended, [3.0, -2.0]), ("errors", cut, [3.0])):
        v = {"a": 0.0, "b": 4.0}
        try:
            got = module.learn(v, steps, 0.5, 0.5) if name == "learn" else module.errors(v, steps, 0.5)
            got = v if name == "learn" else got
        except (NotImplementedError, KeyError) as problem:
            got = None if isinstance(problem, NotImplementedError) else f"KeyError {problem}"
        if got != want:
            problems.append(f"{name}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
