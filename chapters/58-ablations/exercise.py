"""Exercises of chapter 58. Fill in the functions, then run   python exercise.py"""
import sys


def remove_one(means):
    """means[(1, 0, 1)] is the score with parts 0 and 2 switched on. Return for each part what the full learner loses without it."""
    raise NotImplementedError


def interaction_of_two(none, first, second, both):
    """How much more the first part brings when the second is there. The arguments are four scores."""
    raise NotImplementedError


def tuned_and_fresh(tuning, fresh):
    """tuning[i] and fresh[i] are the scores of setting i. Return the tuning score and the fresh score of the setting that wins the tuning."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    means = {(0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 8}                                    # 8 - 2 and 8 - 3
    for name, arguments, want in (("remove_one", (means,), [6, 5]), ("interaction_of_two", (1, 3, 2, 8), 4), ("interaction_of_two", (0, 1, 1, 1), -1), ("interaction_of_two", (5, 7, 6, 8), 0),
                                  ("tuned_and_fresh", ([3, 9, 5], [4, 6, 7]), (9, 6))):
        try:
            got = getattr(module, name)(*arguments)
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
