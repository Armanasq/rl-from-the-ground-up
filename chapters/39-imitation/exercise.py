"""Exercises of chapter 39. Fill in the functions, then run   python exercise.py"""
import sys


def clone(pairs):
    """pairs is a list of (state, action). Return a dictionary with the most frequent action of every state that occurs."""
    raise NotImplementedError


def lost_steps(steps, mistake, back):
    """The expected number of steps spent lost.

    The copy starts on the right way. In each step it gets lost with chance `mistake` if it is on the way,
    and finds back with chance `back` if it is lost. A step counts as lost if the copy is lost after it.
    """
    raise NotImplementedError


def new_data(visited, expert, data):
    """One round of DAgger. visited: the states of the copy's last run. expert: a function from state to action.
    data: the list of (state, action) so far. Return the data for the next copy, as a new list."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # three steps, 10 % mistakes, no way back: 0.1 + 0.19 + 0.271; with way back 0.5: 0.1, then 0.05 + 0.09 = 0.14
    for name, call, want in (("clone", lambda: module.clone([("a", 1), ("b", 0), ("a", 2), ("a", 2)]), {"a": 2, "b": 0}),
                             ("lost_steps", lambda: round(module.lost_steps(3, 0.1, 0), 9), 0.561),
                             ("lost_steps", lambda: round(module.lost_steps(2, 0.1, 0.5), 9), 0.24),
                             ("lost_steps", lambda: round(module.lost_steps(50, 0.02, 0.98), 9), 1.0),
                             ("new_data", lambda: module.new_data([3, 0], lambda s: -s, [(1, -1)]), [(1, -1), (3, -3), (0, 0)])):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
