"""Exercises of chapter 32. Fill in the functions, then run   python exercise.py

q is a dictionary: q[state] is a list with one value per action.
book is the model: book[state, action] = (reward, next state, terminated), the last result of this move.
"""
import copy
import sys


def replay(q, book, pairs, alpha, gamma):
    """Q-learning on the remembered moves `pairs`, in this order. Changes q in place."""
    raise NotImplementedError


def curious_target(q, reward, new, terminated, gamma, kappa, now, last):
    """The target of Dyna-Q+ for a remembered move that was last tried for real at time `last`."""
    raise NotImplementedError


def urgent(q, book, state, gamma, threshold):
    """The value of `state` has just changed. Which moves that lead there should be updated next?

    Returns a list of (change, pair) for those that would change by more than the threshold, largest first.
    """
    raise NotImplementedError


Q = {"a": [0.0, 0.0], "b": [0.0, 2.0], "c": [4.0, 1.0]}
BOOK = {("a", 0): (1, "b", False), ("a", 1): (0, "c", False), ("b", 0): (0, "c", False), ("b", 1): (6, "end", True), ("c", 0): (-1, "a", False)}


def grade(module):
    """Compare a module's functions with answers worked out by hand."""
    problems = []

    def test(name, work, want):
        try:
            got = work()
        except (NotImplementedError, KeyError) as problem:
            got = "nothing yet" if isinstance(problem, NotImplementedError) else f"KeyError {problem}"
        if got != want:
            problems.append(f"{name}: got {got}, expected {want}")

    def replayed(pairs):
        q = copy.deepcopy(Q)
        module.replay(q, BOOK, pairs, 0.5, 0.5)
        return q
    # b1: 2 + 0.5 (6 - 2) = 4, then a0: 0 + 0.5 (1 + 0.5 x 4 - 0) = 1.5; in the other order a0 sees the old 2 and becomes 1
    test("replay backwards", lambda: replayed([("b", 1), ("a", 0)]), {"a": [1.5, 0.0], "b": [0.0, 4.0], "c": [4.0, 1.0]})
    test("replay forwards", lambda: replayed([("a", 0), ("b", 1)]), {"a": [1.0, 0.0], "b": [0.0, 4.0], "c": [4.0, 1.0]})
    # 1 + 0.5 sqrt(109 - 9) + 0.5 x 4 = 8, and without a next state 1 + 5 = 6
    test("curious_target", lambda: module.curious_target(Q, 1, "c", False, 0.5, 0.5, 109, 9), 8.0)
    test("curious_target at an end", lambda: module.curious_target(Q, 1, "end", True, 0.5, 0.5, 109, 9), 6.0)
    # to c lead a1 and b0, both with target 0.5 x 4 = 2; to b leads a0 with 1 + 0.5 x 2 = 2; to a leads c0 with -1, now 4
    test("urgent, c", lambda: sorted(module.urgent(Q, BOOK, "c", 0.5, 0.1)), [(2.0, ("a", 1)), (2.0, ("b", 0))])
    test("urgent, a", lambda: module.urgent(Q, BOOK, "a", 0.5, 0.1), [(5.0, ("c", 0))])
    test("urgent, high threshold", lambda: module.urgent(Q, BOOK, "b", 0.5, 2.5), [])
    q = {**Q, "b": [1.5, 2.0]}
    test("urgent, order", lambda: module.urgent(q, BOOK, "c", 0.5, 0.1), [(2.0, ("a", 1)), (0.5, ("b", 0))])
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
