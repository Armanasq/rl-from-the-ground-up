"""Exercises of chapter 05. Fill in the function and the class, then run   python exercise.py"""
import sys


def target(reward, next_room, terminated, truncated, worth):
    """What one move turned out to be worth: its reward, plus what can still be expected afterwards.

    `worth` is {room: expected total from there}. It has no entry for an end.
    Which of the two flags decides whether anything can still be expected?
    """
    raise NotImplementedError


class Corridor:
    """Five fields in a row, 0 to 4. An episode starts on field 2.

    The actions are "left" and "right" and always work. Fields 0 and 4 are ends. Entering 4 pays 1, everything else 0.
    With a limit, the clock stops the episode after that many moves, unless the last move reached an end.
    reset() returns (field, {}), and step(action) returns (field, reward, terminated, truncated, {}).
    """

    def __init__(self, limit=None):
        raise NotImplementedError

    def reset(self, seed=None):
        raise NotImplementedError

    def step(self, action):
        raise NotImplementedError


def grade(module):
    """Compare a module's function and class with answers worked out by hand."""
    problems = []
    worth = {"G": 8.0, "H": 9.5}
    for case, arguments, want in (("moved to H", (-1, "H", False, False, worth), 8.5), ("reached the charger", (10, "c", True, False, worth), 10),
                                  ("the clock stopped in G", (-1, "G", False, True, worth), 7.0)):
        try:
            got = module.target(*arguments)
        except NotImplementedError:
            got = None
        if got != want:
            problems.append(f"target, {case}: got {'nothing yet' if got is None else got}, expected {want}")
    for limit, actions, want in ((None, ["right", "right"], [(3, 0, False, False), (4, 1, True, False)]),
                                 (None, ["left", "right", "left", "left"], [(1, 0, False, False), (2, 0, False, False), (1, 0, False, False), (0, 0, True, False)]),
                                 (2, ["left", "right"], [(1, 0, False, False), (2, 0, False, True)]),
                                 (2, ["right", "right"], [(3, 0, False, False), (4, 1, True, False)])):
        try:
            env = module.Corridor(limit)
            for _ in range(2):                                    # the second episode must not remember the first
                first = env.reset()
                got = [tuple(env.step(a)[:4]) for a in actions]
        except NotImplementedError:
            first, got = None, None
        if first != (2, {}) or got != want:
            problems.append(f"Corridor, limit {limit}, {' '.join(actions)}: got {'nothing yet' if got is None else got}, expected {want}")
    return problems


if __name__ == "__main__":
    print("\n".join(grade(sys.modules[__name__])) or "Everything is right.")
