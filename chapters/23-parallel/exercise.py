"""Exercises of chapter 23. Fill in the functions, then run   python exercise.py"""
import sys


def real_rows(over, terminated, truncated):
    """Which rows of one robot's log are real moves? A list of True and False.

    over says whether the robot's run was over before the first row. The row after an end is only a new start.
    """
    raise NotImplementedError


def returns(rewards, values, terminated, truncated, gamma):
    """The n-step returns of one robot, as long as the rollout allows. values has one entry more than rewards."""
    raise NotImplementedError


def worth(likeness, moves):
    """How many independent moves are `moves` moves in a row worth, if moves that are k apart have the correlation likeness ** k?"""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems, no, yes = [], False, True
    tidy = lambda x: [round(float(y), 6) for y in x] if isinstance(x, (list, tuple)) else round(float(x), 6)
    # the second robot of the text, then the third, then a run that ends in the last row, then one that is stopped there
    for name, call, want in (("real_rows", lambda: module.real_rows(no, [no, yes, no, no], [no, no, no, yes]), [1, 1, 0, 1]), ("real_rows", lambda: module.real_rows(yes, [no, no], [no, no]), [0, 1]),
                             ("returns", lambda: module.returns([-1, -10], [4, 6, 9], [no, yes], [no, no], 0.5), [-6, -10]), ("returns", lambda: module.returns([-1, -1, 0], [6, 8, 2, 4], [no, no, no], [no, yes, no], 0.5)[:2], [-1, 0]),
                             ("returns", lambda: module.returns([1, 1], [5, 5, 5], [no, no], [no, no], 1), [7, 6]), ("returns", lambda: module.returns([1, 1], [5, 5, 5], [no, yes], [no, yes], 1), [2, 1]),
                             ("worth", lambda: module.worth(0.0, 7), 7), ("worth", lambda: module.worth(1.0, 7), 1), ("worth", lambda: module.worth(0.5, 2), 4 / 3)):
        try:
            got = tidy(call())
        except NotImplementedError:
            got = "nothing yet"
        if got != tidy(want):
            problems.append(f"{name}: got {got}, expected {tidy(want)}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
