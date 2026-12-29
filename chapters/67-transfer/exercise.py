"""Exercises of chapter 67. Fill in the functions, then run   python exercise.py"""
import sys


def one_step_losses(start, jobs, alpha):
    """A job is (best setting c, steepness a) with the loss a / 2 (setting - c)^2. The loss of every job after one step downhill."""
    raise NotImplementedError


def best_waiting_place(jobs, alpha):
    """The start with the smallest sum of the losses after one step."""
    raise NotImplementedError


def combined_move(counts, prices):
    """counts[plan][move] is a list of expected events, prices one price per event.

    Returns the move with the largest promise of any plan, and the promise.
    """
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    jobs = [(0, 1.6), (10, 0.4)]
    counts = [[[2, 1, 0], [1, 0, 0]], [[0, 0, 0], [3, 0, 1]]]          # two plans, two moves, three events
    cases = (("one_step_losses", (5, jobs, 0.5), [0.8, 3.2]),          # 5 x 0.2 = 1, 0.8 x 1;  -5 x 0.8 = -4, 0.2 x 16
             ("one_step_losses", (3, [(1, 1)], 1), [0]),
             ("best_waiting_place", (jobs, 0.5), [8]),                 # weights 1.6 x 0.04 = 0.064 and 0.4 x 0.64 = 0.256
             ("best_waiting_place", ([(0, 1), (6, 2)], 0), [4]),       # no step: 12 / 3
             ("combined_move", (counts, [-1, 5, 0]), [0, 3]),          # promises 3, -1 and 0, -3
             ("combined_move", (counts, [-1, 0, 9]), [1, 6]))          # promises -2, -1 and 0, 6
    problems = []
    for name, given, want in cases:
        try:
            got = getattr(module, name)(*given)
        except NotImplementedError:
            got = None
        numbers = [] if got is None else list(got) if isinstance(got, (list, tuple)) else [got]
        if len(numbers) != len(want) or any(abs(a - b) > 1e-9 for a, b in zip(numbers, want)):
            problems.append(f"{name}{given}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
