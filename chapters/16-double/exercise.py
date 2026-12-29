"""Exercises of chapter 16. Fill in the functions, then run   python exercise.py"""
import sys


def double_target(network, copy, reward, terminated, gamma):
    """The target of Double DQN for one step. network and copy are lists with one value per action of the next state."""
    raise NotImplementedError


def dueling(value, advantages):
    """The Q values of one state, as a list, from one value and a list of advantages. Use the version with the mean."""
    raise NotImplementedError


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []
    # the network prefers action 1, which the copy says is worth 4; the copy's own favourite is worth 10
    for name, call, want in (("double_target", lambda: module.double_target([2, 6, 4], [10, 4, 8], 1, False, 0.5), 3), ("double_target", lambda: module.double_target([2, 6, 4], [10, 4, 8], 1, True, 0.5), 1),
                             ("double_target", lambda: module.double_target([1, 3], [5, 2], 0, False, 1), 2), ("dueling", lambda: module.dueling(3, [1, -1, 3]), [3, 1, 5]), ("dueling", lambda: module.dueling(0, [3, 5]), [-1, 1])):
        try:
            got = call()
        except NotImplementedError:
            got = "nothing yet"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
