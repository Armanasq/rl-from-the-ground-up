"""Exercises of chapter 40. Fill in the functions, then run   python exercise.py"""
import math
import sys


def soft_choice(values, care):
    """The probabilities with which an expert picks options of these values. Option i gets a share
    proportional to exp(values[i] / care)."""
    raise NotImplementedError


def shaped(reward, here, there, gamma):
    """The reward of a move after shaping. here and there are the potentials of the two rooms.
    there is None if the move ends the run, and the potential of an end is 0."""
    raise NotImplementedError


def doubt(copy, expert):
    """copy and expert are the numbers of times each of them did the same thing. Return the chance
    that one such step, drawn from both together, came from the copy."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    close = lambda got, want: isinstance(got, (int, float)) and abs(got - want) < 1e-9
    # two options that differ by 0.3 with care 0.3: the odds are e to 1
    e = math.e
    for name, call, want in (("soft_choice", lambda: module.soft_choice([1.0, 0.7], 0.3)[0], e / (1 + e)),
                             ("soft_choice", lambda: sum(module.soft_choice([1000.0, 1000.0, 999.0], 1.0)), 1.0),
                             ("shaped", lambda: module.shaped(-1, 5, 5, 0.9), -1.5), ("shaped", lambda: module.shaped(10, 5, None, 0.9), 5.0),
                             ("doubt", lambda: module.doubt(1, 3), 0.25), ("doubt", lambda: module.doubt(2, 0), 1.0)):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        except OverflowError:
            got = "a number too large for a computer"
        if not close(got, want):
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
