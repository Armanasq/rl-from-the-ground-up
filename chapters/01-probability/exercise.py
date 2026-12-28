"""Exercises of chapter 01. Fill in the two functions, then run   python exercise.py"""
import sys


def given(distribution, event):
    """The distribution after we have learned that `event` happened.

    `distribution` is {outcome: probability}. `event` is a function that says True or False for an outcome.
    Leave out the outcomes that are ruled out and rescale the rest, so that they sum to 1.
    """
    raise NotImplementedError


def standard_error(samples):
    """How far the average of these samples is typically from the true mean.

    Estimate the variance with n - 1 below the fraction line, then divide by n and take the root.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's two functions with answers worked out by hand."""
    die = {k: 1 / 6 for k in range(1, 7)}
    problems = []
    for case, function, arguments, want in (("a die that shows an even number", "given", (die, lambda k: k % 2 == 0), {2: 1 / 3, 4: 1 / 3, 6: 1 / 3}),
                                            ("totals 6, 5, -13 with 0.5, 0.3, 0.2, given a positive total", "given", ({6: 0.5, 5: 0.3, -13: 0.2}, lambda g: g > 0), {6: 0.625, 5: 0.375}),
                                            ("samples 1, 3", "standard_error", ([1, 3],), 1.0),          # variance 2, over 2, root 1
                                            ("samples 6, 6, 5, -13", "standard_error", ([6, 6, 5, -13],), 4.6726)):   # squares 25 + 25 + 16 + 196 = 262
        try:
            got = getattr(module, function)(*arguments)
        except NotImplementedError:
            got = None
        near = got is not None and (set(got) == set(want) and all(abs(got[k] - want[k]) < 1e-3 for k in want)
                                    if isinstance(want, dict) else abs(got - want) < 1e-3)
        if not near:
            short = lambda v: {k: round(p, 3) for k, p in v.items()} if isinstance(v, dict) else "nothing yet" if v is None else v
            problems.append(f"{function}, {case}: got {short(got)}, expected {short(want)}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Both functions are right.")
